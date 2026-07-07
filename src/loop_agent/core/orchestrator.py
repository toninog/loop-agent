"""The orchestrator: the Ralph-style loop that drives a run end to end.

goal -> evaluate (+ optional clarification/approval) -> agent iteration ->
evidence -> judge -> pass? finish : retry with feedback -> repeat until success,
cancellation, or a configured limit/circuit-breaker trips.

Every stage emits a :class:`RunEvent` (persisted to ``events.jsonl`` and fanned
out on the event bus so the TUI and the Telegram notifier react), and run state
is saved after each transition so an interrupted run can be resumed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from loop_agent.agent.runner import AgentRunner
from loop_agent.core.config import AppConfig
from loop_agent.core.events import EventBus, Quadrant, RunEvent, Stage
from loop_agent.core.limits import LimitTracker
from loop_agent.core.persistence import (
    RunPaths,
    append_event,
    ensure_evaluation_dir,
    save_state,
    write_json,
    write_text,
)
from loop_agent.core.providers import ProviderConfigError, build_provider
from loop_agent.core.run_state import QuadrantStatus, RunPhase, RunState
from loop_agent.goal.evaluator import GoalEvaluator
from loop_agent.goal.schema import GoalSpec
from loop_agent.integrations.telegram import TelegramNotifier
from loop_agent.judge.evaluator import Judge, TestRunner
from loop_agent.judge.evidence import build_evidence_bundle
from loop_agent.vendor.deltaflow_agent import SimpleCancellationToken
from loop_agent.vendor.deltaflow_ai.provider import ModelProvider

ApprovalGate = Callable[[GoalSpec], Awaitable[bool]]
ClarificationGate = Callable[[GoalSpec], Awaitable[str | None]]

MAX_CLARIFICATION_ROUNDS = 3


class Orchestrator:
    """Coordinates evaluation, agent execution, and independent judging."""

    def __init__(
        self,
        config: AppConfig,
        *,
        workspace: Path,
        paths: RunPaths,
        bus: EventBus | None = None,
        notifier: TelegramNotifier | None = None,
        env: dict[str, str] | None = None,
        goal_evaluator_provider: ModelProvider | None = None,
        agent_provider: ModelProvider | None = None,
        judge_provider: ModelProvider | None = None,
        judge_test_runner: TestRunner | None = None,
        auto_approve: bool = True,
        approval_gate: ApprovalGate | None = None,
        clarification_gate: ClarificationGate | None = None,
        start_iteration: int = 0,
        resume_state: RunState | None = None,
    ) -> None:
        self._config = config
        self._workspace = workspace
        self._paths = paths
        self._bus = bus or EventBus()
        self._notifier = notifier
        self._env = env
        self._evaluator_provider = goal_evaluator_provider
        self._agent_provider = agent_provider
        self._judge_provider = judge_provider
        self._judge_test_runner = judge_test_runner
        self._auto_approve = auto_approve
        self._approval_gate = approval_gate
        self._clarification_gate = clarification_gate
        self._start_iteration = start_iteration
        self._resuming = resume_state is not None
        self._runner: AgentRunner | None = None

        self._cancel = SimpleCancellationToken()
        self._pause_event = asyncio.Event()
        self._pause_event.set()  # set == running (not paused)
        self._paused = False

        self.state = resume_state or RunState(run_id=paths.run_id, workspace=str(workspace))
        self.state.iteration = max(self.state.iteration, self._start_iteration)

        # Persist every event that flows on the bus exactly once (orchestrator
        # AND agent-runner events), then let other listeners react.
        # Store unsubscribe callbacks so teardown() can clean up when a new run
        # replaces this orchestrator on the same bus.
        self._unsubscribes: list[Callable[[], None]] = []
        self._unsubscribes.append(self._bus.subscribe(self._persist_event))
        if notifier is not None:
            self._unsubscribes.append(self._bus.subscribe(notifier.handle_event))

    def _persist_event(self, event: RunEvent) -> None:
        append_event(self._paths, event)

    def teardown(self) -> None:
        """Unsubscribe all bus listeners registered by this orchestrator.

        Call before discarding this instance (e.g. when starting a new run on
        the same bus) to prevent duplicate event delivery.
        """
        for unsub in self._unsubscribes:
            unsub()
        self._unsubscribes.clear()

    # ----- control -----

    @property
    def bus(self) -> EventBus:
        return self._bus

    def cancel(self) -> None:
        self._cancel.cancel()

    def pause(self) -> None:
        self._paused = True
        self._pause_event.clear()

    def resume(self) -> None:
        self._paused = False
        self._pause_event.set()

    @property
    def is_paused(self) -> bool:
        return self._paused

    def queue_agent_message(self, text: str) -> bool:
        """Queue an ad-hoc user message/steering comment for the running agent.

        Returns True if an agent is active and the message was queued. The
        message is injected into the agent's next turn (e.g. to add context or
        request a status update). Never raises.
        """
        if self._runner is None:
            return False
        self._runner.steer(text)
        self._bus.emit_nowait(
            RunEvent(stage=Stage.LOG, quadrant=Quadrant.AGENT, message=f"you → agent: {text}")
        )
        return True

    async def _wait_if_paused(self) -> None:
        if not self._pause_event.is_set():
            await self._emit(Stage.RUN_PAUSED, Quadrant.SYSTEM, "Run paused")
            await self._pause_event.wait()
            await self._emit(Stage.RUN_RESUMED, Quadrant.SYSTEM, "Run resumed")

    def _cancelled(self) -> bool:
        return self._cancel.is_cancelled()

    # ----- main entry -----

    async def execute(self, goal_text: str) -> RunState:
        """Run the full loop for ``goal_text`` and return the final state.

        On resume, phases that already completed (evaluation, approval) are
        skipped by reusing the snapshotted :class:`GoalSpec`, and iteration
        numbering continues from where it left off.
        """
        if not self.state.original_goal:
            self.state.original_goal = goal_text
        self.state.workspace = str(self._workspace)
        write_text(self._paths.goal_txt, self.state.original_goal)
        save_state(self._paths, self.state)

        try:
            if self._resuming:
                resumed = await self._resume_if_possible()
                if resumed:
                    return self.state

            await self._emit(Stage.GOAL_SUBMITTED, Quadrant.GOAL, "Goal submitted")
            self._set_quadrant("goal", QuadrantStatus.PASSED)

            spec = await self._evaluate(self.state.original_goal)
            if spec is None:
                return self.state
            if not await self._approve(spec):
                return self.state
            await self._run_loop(spec)
        except Exception as exc:  # noqa: BLE001 - orchestrator must not crash the app
            await self._emit(
                Stage.SYSTEM_ERROR,
                Quadrant.SYSTEM,
                f"Unexpected error: {type(exc).__name__}: {exc}",
            )
            await self._finalize(RunPhase.ERRORED, "error", f"{type(exc).__name__}: {exc}")
        return self.state

    async def _resume_if_possible(self) -> bool:
        """Resume from snapshotted state, skipping any completed phases.

        Returns True if the run was handled via the resume path (evaluation was
        skipped), False if a full run is still required (no usable saved spec).
        """
        # If the run already reached a terminal state, don't re-run anything.
        # The user can submit a follow-up task via "continue" mode.
        terminal_phases = {"passed", "failed", "cancelled", "errored"}
        if self.state.phase.value in terminal_phases:
            status_label = self.state.final_status or self.state.phase.value
            await self._emit(
                Stage.RUN_RESUMED,
                Quadrant.SYSTEM,
                f"Run {self._paths.run_id} already finished ({status_label}). "
                "Submit a follow-up task to continue, or start a new goal.",
            )
            self._set_quadrant("goal", QuadrantStatus.PASSED)
            self._set_quadrant("goal_evaluator", QuadrantStatus.PASSED)
            return True

        spec = self._resume_spec()
        if spec is None:
            await self._emit(
                Stage.LOG,
                Quadrant.SYSTEM,
                "No usable saved goal spec; re-running goal evaluation.",
            )
            return False

        # Run was interrupted mid-execution (not terminal). Resume the loop
        # from the current iteration, skipping evaluation/approval.
        await self._emit(
            Stage.RUN_RESUMED,
            Quadrant.SYSTEM,
            f"Resuming run {self._paths.run_id} from iteration {self._start_iteration} "
            "(goal evaluation already complete, skipping).",
        )
        self._set_quadrant("goal", QuadrantStatus.PASSED)
        self._set_quadrant("goal_evaluator", QuadrantStatus.PASSED)

        if not self.state.approved and not await self._approve(spec):
            return True
        await self._run_loop(spec)
        return True

    def _resume_spec(self) -> GoalSpec | None:
        """Reconstruct the saved GoalSpec if it is usable, else None."""
        if not self.state.goal_spec:
            return None
        try:
            spec = GoalSpec.model_validate(self.state.goal_spec)
        except ValueError:
            return None
        if spec.requires_user_clarification and not spec.success_criteria:
            return None
        return spec

    # ----- continue (augment after completion) -----

    async def continue_goal(self, additional_task: str) -> RunState:
        """Continue a completed run with an additional task.

        Reuses the existing GoalSpec and workspace state, skipping evaluation
        entirely. The additional task is injected as agent feedback so it
        continues from the current workspace state, appending to the same run
        directory and audit trail. Useful for "now also do X" follow-ups.
        """
        spec = self._resume_spec()
        if spec is None:
            await self._emit(
                Stage.SYSTEM_ERROR,
                Quadrant.SYSTEM,
                "Cannot continue: no valid GoalSpec from the prior run.",
            )
            return self.state

        # Reset phase so the loop can run again.
        self.state.phase = RunPhase.AGENT_RUNNING
        self.state.final_status = None
        self.state.final_summary = None
        self.state.consecutive_failures = 0
        save_state(self._paths, self.state)

        await self._emit(
            Stage.GOAL_SUBMITTED,
            Quadrant.GOAL,
            f"Follow-up task: {additional_task}",
        )
        self._set_quadrant("goal", QuadrantStatus.PASSED)
        self._set_quadrant("goal_evaluator", QuadrantStatus.PASSED)

        # Append the additional task to the goal spec's normalized goal for
        # context, then run the loop with the additional task as "feedback" so
        # the agent picks up where it left off.
        try:
            await self._run_loop(spec, initial_feedback=additional_task)
        except Exception as exc:  # noqa: BLE001 - orchestrator must not crash
            await self._emit(
                Stage.SYSTEM_ERROR,
                Quadrant.SYSTEM,
                f"Unexpected error: {type(exc).__name__}: {exc}",
            )
            await self._finalize(RunPhase.ERRORED, "error", f"{type(exc).__name__}: {exc}")
        return self.state

    # ----- evaluation -----

    async def _evaluate(self, goal_text: str) -> GoalSpec | None:
        try:
            provider = self._evaluator_provider or build_provider(
                self._config.goal_evaluator.model, env=self._env
            )
        except ProviderConfigError as exc:
            await self._emit(Stage.SYSTEM_ERROR, Quadrant.GOAL_EVALUATOR, str(exc))
            await self._finalize(RunPhase.ERRORED, "error", str(exc))
            return None

        evaluator = GoalEvaluator(provider, config=self._config.goal_evaluator, bus=self._bus)
        self.state.phase = RunPhase.EVALUATING
        self._set_quadrant("goal_evaluator", QuadrantStatus.RUNNING)
        await self._emit(Stage.EVALUATION_STARTED, Quadrant.GOAL_EVALUATOR, "Evaluating goal")

        feedback: str | None = None
        for _ in range(MAX_CLARIFICATION_ROUNDS):
            result = await evaluator.evaluate(goal_text, feedback=feedback)
            spec = result.spec
            write_json(
                self._paths.evaluator_output_json,
                {
                    "raw_output": result.raw_output,
                    "attempts": result.attempts,
                    "error": result.error,
                    "parse_errors": result.parse_errors,
                },
            )
            write_json(self._paths.goal_spec_json, spec.model_dump(mode="json"))
            self.state.goal_spec = spec.model_dump(mode="json")
            save_state(self._paths, self.state)
            await self._emit(
                Stage.EVALUATION_COMPLETED, Quadrant.GOAL_EVALUATOR, spec.summary()
            )

            if not spec.requires_user_clarification:
                self._set_quadrant("goal_evaluator", QuadrantStatus.PASSED)
                return spec

            await self._emit(
                Stage.REQUIRES_CLARIFICATION,
                Quadrant.GOAL_EVALUATOR,
                "; ".join(spec.clarifying_questions) or "clarification required",
            )
            self.state.phase = RunPhase.AWAITING_CLARIFICATION
            self._set_quadrant("goal_evaluator", QuadrantStatus.WAITING)
            if self._clarification_gate is None:
                await self._finalize(
                    RunPhase.FAILED, "needs_clarification", spec.summary()
                )
                return None
            answer = await self._clarification_gate(spec)
            if not answer:
                await self._finalize(RunPhase.CANCELLED, "cancelled", "clarification not provided")
                return None
            feedback = answer

        await self._finalize(
            RunPhase.FAILED, "needs_clarification", "still ambiguous after clarification"
        )
        return None

    # ----- approval -----

    async def _approve(self, spec: GoalSpec) -> bool:
        if self._auto_approve:
            approved = True
        else:
            self.state.phase = RunPhase.AWAITING_APPROVAL
            self._set_quadrant("goal", QuadrantStatus.WAITING)
            save_state(self._paths, self.state)
            approved = await self._approval_gate(spec) if self._approval_gate else True

        if not approved:
            await self._emit(Stage.GOAL_REJECTED, Quadrant.GOAL, "Goal evaluation rejected")
            await self._finalize(RunPhase.CANCELLED, "rejected", "user rejected the goal spec")
            return False

        self.state.approved = True
        save_state(self._paths, self.state)
        await self._emit(Stage.GOAL_APPROVED, Quadrant.GOAL, "Goal approved")
        return True

    # ----- agent/judge loop -----

    async def _run_loop(
        self, spec: GoalSpec, *, initial_feedback: str | None = None
    ) -> None:
        try:
            agent_provider = self._agent_provider or build_provider(
                self._config.agent.model, env=self._env
            )
            judge_provider = self._judge_provider or build_provider(
                self._config.judge.model, env=self._env
            )
        except ProviderConfigError as exc:
            await self._emit(Stage.SYSTEM_ERROR, Quadrant.SYSTEM, str(exc))
            await self._finalize(RunPhase.ERRORED, "error", str(exc))
            return

        runner = AgentRunner(
            provider=agent_provider,
            config=self._config.agent,
            goal_spec=spec,
            workspace=self._workspace,
            paths=self._paths,
            bus=self._bus,
            start_iteration=max(self._start_iteration, self.state.iteration),
        )
        self._runner = runner
        judge = Judge(
            judge_provider,
            config=self._config.judge,
            workspace=self._workspace,
            test_runner=self._judge_test_runner,
            bus=self._bus,
        )
        tracker = LimitTracker(self._config.agent.limits)
        feedback: str | None = initial_feedback

        while True:
            if self._cancelled():
                await self._finalize(RunPhase.CANCELLED, "cancelled", "run cancelled")
                return
            await self._wait_if_paused()

            reason = tracker.exceeded_reason()
            if reason is not None:
                await self._emit(Stage.SYSTEM_ERROR, Quadrant.SYSTEM, reason)
                await self._finalize(RunPhase.FAILED, "limit_reached", reason)
                return
            tracker.record_iteration()

            # ---- agent ----
            self.state.phase = RunPhase.AGENT_RUNNING
            self._set_quadrant("agent", QuadrantStatus.RUNNING)
            save_state(self._paths, self.state)
            iteration = await runner.run_iteration(feedback=feedback, signal=self._cancel)
            self.state.iteration = runner.iteration
            if iteration.limit_reached:
                await self._emit(Stage.SYSTEM_ERROR, Quadrant.AGENT, iteration.error or "limit")
                await self._finalize(
                    RunPhase.FAILED, "limit_reached", iteration.error or "iterations"
                )
                return
            if iteration.error:
                await self._emit(Stage.SYSTEM_ERROR, Quadrant.AGENT, iteration.error)
                self._set_quadrant("agent", QuadrantStatus.ERRORED)
                tracker.record_failure()
                self.state.consecutive_failures = tracker.consecutive_failures
                breaker = tracker.exceeded_reason()
                if breaker is not None:
                    await self._finalize(RunPhase.FAILED, "limit_reached", breaker)
                    return
                feedback = f"The previous attempt errored: {iteration.error}"
                await self._emit(Stage.RETRY_STARTED, Quadrant.AGENT, "Retrying after error")
                continue
            self._set_quadrant("agent", QuadrantStatus.PASSED)

            if self._cancelled():
                await self._finalize(RunPhase.CANCELLED, "cancelled", "run cancelled")
                return

            # ---- judge ----
            self.state.phase = RunPhase.JUDGING
            self.state.judge_evaluation = runner.iteration
            self._set_quadrant("judge", QuadrantStatus.RUNNING)
            save_state(self._paths, self.state)
            await self._emit(
                Stage.JUDGE_STARTED, Quadrant.JUDGE, "Judging attempt", runner.iteration
            )
            eval_dir = ensure_evaluation_dir(self._paths, runner.iteration)
            bundle = build_evidence_bundle(
                spec,
                iteration.final_output,
                iteration_dir=iteration.directory,
                workspace=self._workspace,
            )
            evaluation = await judge.evaluate(
                bundle, evaluation_dir=eval_dir, signal=self._cancel
            )
            write_json(eval_dir / "judge_report.json", evaluation.report.model_dump(mode="json"))

            if evaluation.report.passed:
                tracker.record_success()
                self.state.consecutive_failures = 0
                self._set_quadrant("judge", QuadrantStatus.PASSED)
                await self._emit(
                    Stage.JUDGE_PASSED, Quadrant.JUDGE, evaluation.report.summary,
                    runner.iteration,
                )
                await self._finalize(RunPhase.PASSED, "success", evaluation.report.summary)
                return

            # ---- failure -> retry ----
            self._set_quadrant("judge", QuadrantStatus.FAILED)
            tracker.record_failure()
            self.state.consecutive_failures = tracker.consecutive_failures
            await self._emit(
                Stage.JUDGE_FAILED, Quadrant.JUDGE, evaluation.report.summary, runner.iteration
            )
            breaker = tracker.exceeded_reason()
            if breaker is not None:
                await self._finalize(RunPhase.FAILED, "limit_reached", breaker)
                return
            feedback = evaluation.report.feedback()
            self._set_quadrant("agent", QuadrantStatus.WAITING)
            await self._emit(Stage.RETRY_STARTED, Quadrant.AGENT, "Retrying with judge feedback")

    # ----- helpers -----

    def _set_quadrant(self, quadrant: str, status: QuadrantStatus) -> None:
        self.state.set_quadrant(quadrant, status)
        save_state(self._paths, self.state)

    async def _finalize(self, phase: RunPhase, status: str, summary: str) -> None:
        self.state.phase = phase
        self.state.final_status = status
        self.state.final_summary = summary
        self._write_final_report()
        save_state(self._paths, self.state)
        stage = Stage.FINAL_SUCCESS if phase == RunPhase.PASSED else Stage.FINAL_FAILURE
        await self._emit(stage, Quadrant.SYSTEM, summary or status)

    def _write_final_report(self) -> None:
        spec = self.state.goal_spec or {}
        lines = [
            f"# Run {self.state.run_id}",
            "",
            f"- Status: {self.state.final_status}",
            f"- Phase: {self.state.phase}",
            f"- Workspace: {self.state.workspace}",
            f"- Iterations: {self.state.iteration}",
            f"- Consecutive failures: {self.state.consecutive_failures}",
            "",
            "## Goal",
            self.state.original_goal,
            "",
            "## Normalized goal",
            str(spec.get("normalized_goal", "")),
            "",
            "## Summary",
            self.state.final_summary or "(none)",
        ]
        write_text(self._paths.final_report_md, "\n".join(lines))

    async def _emit(
        self,
        stage: Stage,
        quadrant: Quadrant,
        message: str,
        iteration: int | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        event = RunEvent(
            stage=stage,
            quadrant=quadrant,
            message=message,
            iteration=iteration,
            data=data or {},
        )
        await self._bus.emit(event)
