"""Tests for resume support."""

from __future__ import annotations

import json
from pathlib import Path

from loop_agent.core.config import AppConfig, ToolPermissions
from loop_agent.core.orchestrator import Orchestrator
from loop_agent.core.persistence import create_run, save_state
from loop_agent.core.resume import list_run_summaries, load_resume
from loop_agent.core.run_state import RunPhase, RunState
from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

SPEC_JSON = {
    "original_goal": "greeting",
    "normalized_goal": "Create greeting.txt with hello",
    "success_criteria": ["greeting.txt exists"],
    "expected_artifacts": ["greeting.txt"],
    "requires_user_clarification": False,
}
FAIL_REPORT = {"status": "fail", "summary": "no", "failures": ["x"], "confidence": "high"}
PASS_REPORT = {"status": "pass", "summary": "ok", "confidence": "high"}


def _stream(content: str) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(message=AssistantMessage(content=content)),
    ]


def _config(tmp_path: Path, max_iterations: int) -> AppConfig:
    config = AppConfig()
    config.runs_dir = str(tmp_path / ".runs")
    config.agent.tools = ToolPermissions(file_edit=True, shell=False)
    config.agent.limits.max_iterations = max_iterations
    config.judge.tools = ToolPermissions(pytest=False, file_edit=False, shell=False)
    return config


async def test_interrupted_run_is_resumable_and_continues(tmp_path: Path) -> None:
    """A truly interrupted run (process killed mid-agent) can be resumed."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config = _config(tmp_path, max_iterations=3)
    paths = create_run(config.runs_dir, run_id="run-A")

    # Simulate interrupted: save state as AGENT_RUNNING (non-terminal phase).
    state = RunState(run_id="run-A", workspace=str(workspace))
    state.original_goal = "make greeting"
    state.phase = RunPhase.AGENT_RUNNING
    state.approved = True
    state.iteration = 1
    state.goal_spec = SPEC_JSON
    paths.goal_txt.write_text("make greeting")
    save_state(paths, state)
    (paths.agent_iterations_dir / "001").mkdir(parents=True, exist_ok=True)

    # Shows as resumable.
    summaries = list_run_summaries(config.runs_dir)
    assert any(s.run_id == "run-A" and s.resumable for s in summaries)

    # Resume: skips evaluation, continues from iteration 1.
    info = load_resume(config.runs_dir, "run-A")
    assert info is not None
    assert info.next_iteration == 1

    evaluator_provider = FakeProvider(streams=[])
    orch = Orchestrator(
        config,
        workspace=workspace,
        paths=info.paths,
        goal_evaluator_provider=evaluator_provider,
        agent_provider=FakeProvider(streams=[_stream("done")]),
        judge_provider=FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))]),
        start_iteration=info.next_iteration,
        resume_state=info.state,
    )
    state2 = await orch.execute("make greeting")
    assert state2.phase == RunPhase.PASSED
    assert evaluator_provider.calls == []  # evaluation was skipped
    assert info.paths.agent_iteration_dir(2).is_dir()


async def test_terminal_run_does_not_re_execute(tmp_path: Path) -> None:
    """A run that already finished (passed/failed) does NOT re-run the loop."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config = _config(tmp_path, max_iterations=3)
    paths = create_run(config.runs_dir, run_id="run-done")

    state = RunState(run_id="run-done", workspace=str(workspace))
    state.original_goal = "make greeting"
    state.phase = RunPhase.FAILED
    state.final_status = "limit_reached"
    state.approved = True
    state.iteration = 2
    state.goal_spec = SPEC_JSON
    paths.goal_txt.write_text("make greeting")
    save_state(paths, state)

    # Not resumable (terminal state).
    summaries = list_run_summaries(config.runs_dir)
    match = next(s for s in summaries if s.run_id == "run-done")
    assert match.resumable is False

    # Execute with resume_state: should NOT call agent or judge.
    info = load_resume(config.runs_dir, "run-done")
    agent_provider = FakeProvider(streams=[_stream("should not run")])
    orch = Orchestrator(
        config,
        workspace=workspace,
        paths=info.paths,
        goal_evaluator_provider=FakeProvider(streams=[]),
        agent_provider=agent_provider,
        judge_provider=FakeProvider(streams=[]),
        start_iteration=info.next_iteration,
        resume_state=info.state,
    )
    state2 = await orch.execute("make greeting")
    # Phase stays FAILED — nothing re-ran.
    assert state2.phase == RunPhase.FAILED
    assert agent_provider.calls == []


async def test_continue_goal_on_terminal_run(tmp_path: Path) -> None:
    """After a terminal run, continue_goal can add follow-up work."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config = _config(tmp_path, max_iterations=3)
    paths = create_run(config.runs_dir, run_id="run-C")

    state = RunState(run_id="run-C", workspace=str(workspace))
    state.original_goal = "make greeting"
    state.phase = RunPhase.PASSED
    state.final_status = "success"
    state.approved = True
    state.iteration = 1
    state.goal_spec = SPEC_JSON
    paths.goal_txt.write_text("make greeting")
    save_state(paths, state)

    info = load_resume(config.runs_dir, "run-C")
    orch = Orchestrator(
        config,
        workspace=workspace,
        paths=info.paths,
        goal_evaluator_provider=FakeProvider(streams=[]),
        agent_provider=FakeProvider(streams=[_stream("follow-up done")]),
        judge_provider=FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))]),
        start_iteration=info.next_iteration,
        resume_state=info.state,
    )
    # Execute picks up the terminal state and returns without re-running.
    await orch.execute("make greeting")
    assert orch.state.phase == RunPhase.PASSED

    # Now continue_goal should work (new agent/judge cycle).
    orch._agent_provider = FakeProvider(streams=[_stream("extra work done")])
    orch._judge_provider = FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))])
    state2 = await orch.continue_goal("also add farewell.txt")
    assert state2.phase == RunPhase.PASSED
    assert state2.iteration > 1


def test_load_resume_missing_run(tmp_path: Path) -> None:
    assert load_resume(tmp_path / ".runs", "nope") is None


def test_completed_run_not_flagged_resumable(tmp_path: Path) -> None:
    config = _config(tmp_path, max_iterations=1)
    paths = create_run(config.runs_dir, run_id="done-run")
    state = RunState(run_id="done-run", workspace=str(tmp_path))
    state.phase = RunPhase.PASSED
    state.final_status = "success"
    paths.goal_txt.write_text("done goal")
    save_state(paths, state)
    summaries = list_run_summaries(config.runs_dir)
    match = next(s for s in summaries if s.run_id == "done-run")
    assert match.resumable is False
