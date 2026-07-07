"""Agent runner: drives the vendored harness across loop iterations.

One :class:`AgentRunner` owns a single :class:`AgentHarness` for the whole run so
the conversation transcript persists across iterations. Each call to
``run_iteration`` runs the harness until it stops (no more tool calls), writing
per-iteration artifacts (prompt, final output, tool-call audit, diff). Judge
failure reports are injected as follow-up prompts, so the agent continues from
the current workspace state instead of restarting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loop_agent.agent.system_prompt import (
    build_agent_system_prompt,
    build_agent_task_prompt,
    build_feedback_prompt,
)
from loop_agent.core.config import AgentConfig
from loop_agent.core.events import EventBus, Quadrant, RunEvent, Stage, emit_log
from loop_agent.core.persistence import RunPaths, ensure_iteration_dir, write_json, write_text
from loop_agent.goal.schema import GoalSpec
from loop_agent.tools.registry import ToolContext, build_agent_tools
from loop_agent.vendor.deltaflow_agent import (
    AgentHarness,
    AgentHarnessConfig,
    AssistantMessage,
)
from loop_agent.vendor.deltaflow_agent.events import (
    ErrorEvent,
    MessageEndEvent,
    ThinkingDeltaEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from loop_agent.vendor.deltaflow_ai.provider import CancellationToken, ModelProvider

DEFAULT_MAX_TURNS_PER_ITERATION = 50


@dataclass(slots=True)
class IterationResult:
    """Outcome of a single agent iteration."""

    iteration: int
    final_output: str
    tool_call_count: int
    directory: Path
    error: str | None = None
    limit_reached: bool = False


class AgentRunner:
    """Executes a goal spec over one or more harness iterations."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        config: AgentConfig,
        goal_spec: GoalSpec,
        workspace: Path,
        paths: RunPaths,
        bus: EventBus | None = None,
        max_turns_per_iteration: int = DEFAULT_MAX_TURNS_PER_ITERATION,
        start_iteration: int = 0,
    ) -> None:
        self._config = config
        self._goal_spec = goal_spec
        self._workspace = workspace
        self._paths = paths
        self._bus = bus
        self._iteration = start_iteration
        self.max_iterations = max(1, config.limits.max_iterations)

        self._context = ToolContext(
            workspace=workspace,
            tools=config.tools,
            safety=config.safety,
            audit_path=paths.root / "tool_calls.jsonl",
            command_outputs_dir=paths.root / "command_outputs",
            max_command_runtime_seconds=config.limits.max_command_runtime_seconds,
        )
        registry = build_agent_tools(self._context)
        self._tool_names = registry.names()
        system = build_agent_system_prompt(
            goal_spec, workspace, base_prompt=config.system_prompt
        )
        self._harness = AgentHarness(
            AgentHarnessConfig(
                provider=provider,
                model=config.model.name,
                system=system,
                tools=registry.tools,
                max_turns=max_turns_per_iteration,
            )
        )

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def tool_names(self) -> list[str]:
        return list(self._tool_names)

    @property
    def transcript(self) -> tuple[object, ...]:
        return self._harness.messages

    def steer(self, content: str) -> None:
        """Queue an ad-hoc user message for the active or next agent turn."""
        self._harness.steer(content)

    async def run_iteration(
        self,
        *,
        feedback: str | None = None,
        signal: CancellationToken | None = None,
    ) -> IterationResult:
        """Run one agent iteration, returning its result and writing artifacts."""
        if self._iteration >= self.max_iterations:
            return IterationResult(
                iteration=self._iteration,
                final_output="",
                tool_call_count=0,
                directory=self._paths.agent_iteration_dir(self._iteration),
                error=f"max_iterations ({self.max_iterations}) reached",
                limit_reached=True,
            )

        self._iteration += 1
        iteration = self._iteration
        it_dir = ensure_iteration_dir(self._paths, iteration)

        # Point tool auditing at this iteration's directory.
        self._context.audit_path = it_dir / "tool_calls.jsonl"
        self._context.command_outputs_dir = it_dir / "command_outputs"

        if feedback is not None:
            prompt = build_feedback_prompt(feedback, iteration - 1)
        else:
            prompt = build_agent_task_prompt(self._goal_spec)

        write_json(
            it_dir / "prompt.json",
            {"iteration": iteration, "feedback": feedback, "prompt": prompt},
        )
        await self._emit(Stage.AGENT_STARTED, f"Agent iteration {iteration} started", iteration)

        final_output, tool_count, error = await self._drive(prompt, iteration, signal)

        write_text(it_dir / "output.md", final_output or "(no final output)")
        self._write_diff(it_dir)

        await self._emit(
            Stage.AGENT_COMPLETED,
            f"Agent iteration {iteration} completed ({tool_count} tool calls)",
            iteration,
        )
        return IterationResult(
            iteration=iteration,
            final_output=final_output,
            tool_call_count=tool_count,
            directory=it_dir,
            error=error,
        )

    async def _drive(
        self,
        prompt: str,
        iteration: int,
        signal: CancellationToken | None,
    ) -> tuple[str, int, str | None]:
        final_output = ""
        tool_count = 0
        error: str | None = None
        thinking = ""
        await emit_log(
            self._bus,
            Quadrant.AGENT,
            f"→ prompt (iter {iteration}):\n{prompt}",
            iteration=iteration,
        )
        try:
            async for event in self._harness.prompt(prompt):
                if isinstance(event, ThinkingDeltaEvent):
                    thinking += event.delta
                elif isinstance(event, ToolExecutionStartEvent):
                    call = event.tool_call
                    await emit_log(
                        self._bus,
                        Quadrant.AGENT,
                        f"⚙ tool call: {call.name}({call.arguments})",
                        iteration=iteration,
                    )
                elif isinstance(event, ToolExecutionEndEvent):
                    tool_count += 1
                    result = event.result
                    await emit_log(
                        self._bus,
                        Quadrant.AGENT,
                        f"↳ tool {result.name} "
                        f"[{'ok' if result.ok else 'failed'}]:\n{result.content}",
                        iteration=iteration,
                    )
                    await self._emit(
                        Stage.AGENT_CHECKPOINT,
                        f"tool {result.name}: {'ok' if result.ok else 'failed'}",
                        iteration,
                    )
                elif isinstance(event, MessageEndEvent) and isinstance(
                    event.message, AssistantMessage
                ):
                    if thinking.strip():
                        await emit_log(
                            self._bus,
                            Quadrant.AGENT,
                            f"…thinking:\n{thinking}",
                            iteration=iteration,
                        )
                        thinking = ""
                    if event.message.content:
                        await emit_log(
                            self._bus,
                            Quadrant.AGENT,
                            f"← assistant:\n{event.message.content}",
                            iteration=iteration,
                        )
                        if not event.message.tool_calls:
                            final_output = event.message.content
                elif isinstance(event, ErrorEvent) and not event.recoverable:
                    error = event.message
        except Exception as exc:  # noqa: BLE001 - harness isolation boundary
            error = f"{type(exc).__name__}: {exc}"
        return final_output, tool_count, error

    def _write_diff(self, it_dir: Path) -> None:
        """Best-effort capture of the workspace diff (git repos only)."""
        import subprocess  # noqa: PLC0415 - local, best-effort evidence capture

        diff_text = ""
        try:
            completed = subprocess.run(
                ["git", "-C", str(self._workspace), "diff", "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            diff_text = completed.stdout
        except (OSError, subprocess.SubprocessError):
            diff_text = ""
        if not diff_text:
            diff_text = "(no tracked diff captured; workspace may not be a git repo)\n"
        write_text(it_dir / "diffs.patch", diff_text)

    async def _emit(self, stage: Stage, message: str, iteration: int) -> None:
        if self._bus is None:
            return
        await self._bus.emit(
            RunEvent(stage=stage, quadrant=Quadrant.AGENT, message=message, iteration=iteration)
        )
