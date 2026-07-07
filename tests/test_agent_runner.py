"""Tests for the Agent runner and iteration/feedback loop."""

from __future__ import annotations

from pathlib import Path

from loop_agent.agent.runner import AgentRunner
from loop_agent.core.config import AgentConfig, LoopLimits, SafetyConfig, ToolPermissions
from loop_agent.core.persistence import create_run, read_jsonl
from loop_agent.goal.schema import GoalSpec
from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage, UserMessage
from loop_agent.vendor.deltaflow_agent.tools import ToolCall
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

SPEC = GoalSpec(
    original_goal="write a greeting file",
    normalized_goal="Create greeting.txt containing 'hello'",
    success_criteria=["greeting.txt exists with 'hello'"],
    validation_plan=["read greeting.txt"],
)


def _tool_turn(tool_id: str, name: str, args: dict[str, object]) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(
            message=AssistantMessage(
                content="",
                tool_calls=[ToolCall(id=tool_id, name=name, arguments=args)],
            )
        ),
    ]


def _final_turn(text: str) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(message=AssistantMessage(content=text)),
    ]


def _config(tmp_path: Path, max_iterations: int = 10) -> AgentConfig:
    return AgentConfig(
        tools=ToolPermissions(file_edit=True, shell=False),
        safety=SafetyConfig(),
        limits=LoopLimits(max_iterations=max_iterations),
    )


def _runner(provider: FakeProvider, tmp_path: Path, workspace: Path, **kw: object) -> AgentRunner:
    paths = create_run(tmp_path / ".runs", run_id="agent")
    return AgentRunner(
        provider=provider,
        config=_config(tmp_path, **kw),  # type: ignore[arg-type]
        goal_spec=SPEC,
        workspace=workspace,
        paths=paths,
    )


async def test_iteration_writes_artifacts_and_runs_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = FakeProvider(
        streams=[
            _tool_turn("t1", "write_file", {"path": "greeting.txt", "content": "hello"}),
            _final_turn("Created greeting.txt with 'hello'. Verified it exists."),
        ]
    )
    runner = _runner(provider, tmp_path, workspace)
    result = await runner.run_iteration()

    assert result.iteration == 1
    assert result.error is None
    assert result.tool_call_count == 1
    assert "greeting.txt" in result.final_output
    # File actually written in the workspace.
    assert (workspace / "greeting.txt").read_text() == "hello"
    # Artifacts persisted.
    assert (result.directory / "prompt.json").is_file()
    assert (result.directory / "output.md").is_file()
    assert (result.directory / "diffs.patch").is_file()
    tool_calls = read_jsonl(result.directory / "tool_calls.jsonl")
    assert tool_calls and tool_calls[-1]["tool"] == "write_file"


async def test_feedback_injection_continues_transcript(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = FakeProvider(
        streams=[
            _final_turn("First attempt done."),
            _final_turn("Applied the fix from the judge."),
        ]
    )
    runner = _runner(provider, tmp_path, workspace)
    first = await runner.run_iteration()
    assert first.iteration == 1

    second = await runner.run_iteration(feedback="greeting.txt missing the newline")
    assert second.iteration == 2
    assert second.directory != first.directory

    # The transcript must contain BOTH prompts (continuation, not restart), and
    # the feedback text must be present in a later user message.
    user_contents = [
        m.content for m in runner.transcript if isinstance(m, UserMessage)
    ]
    assert len(user_contents) == 2
    assert any("greeting.txt missing the newline" in c for c in user_contents)


async def test_max_iterations_enforced(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = FakeProvider(streams=[_final_turn("done"), _final_turn("again")])
    runner = _runner(provider, tmp_path, workspace, max_iterations=1)
    first = await runner.run_iteration()
    assert first.iteration == 1
    assert first.limit_reached is False

    blocked = await runner.run_iteration()
    assert blocked.limit_reached is True
    assert "max_iterations" in (blocked.error or "")
    assert runner.iteration == 1  # not incremented past the cap


async def test_disabled_tool_not_offered(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = FakeProvider(streams=[_final_turn("done")])
    runner = _runner(provider, tmp_path, workspace)
    assert "write_file" in runner.tool_names
    assert "shell" not in runner.tool_names  # shell disabled in _config
