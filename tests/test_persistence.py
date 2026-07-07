"""Tests for persistence, run state, events, and audit."""

from __future__ import annotations

from pathlib import Path

from loop_agent.core.events import EventBus, Quadrant, RunEvent, Stage
from loop_agent.core.persistence import (
    append_event,
    create_run,
    ensure_evaluation_dir,
    ensure_iteration_dir,
    list_runs,
    load_state,
    open_run,
    read_events,
    save_state,
)
from loop_agent.core.run_state import QuadrantStatus, RunPhase, RunState
from loop_agent.logging.audit import CommandRecord, ToolCallRecord, record_command


def test_create_run_builds_layout(tmp_path: Path) -> None:
    paths = create_run(tmp_path / ".runs")
    assert paths.root.is_dir()
    assert paths.telegram_dir.is_dir()
    assert paths.agent_iterations_dir.is_dir()
    assert paths.judge_evaluations_dir.is_dir()
    assert paths.run_id in list_runs(tmp_path / ".runs")


def test_iteration_and_evaluation_dirs(tmp_path: Path) -> None:
    paths = create_run(tmp_path / ".runs", run_id="run-1")
    it_dir = ensure_iteration_dir(paths, 1)
    assert it_dir == paths.agent_iteration_dir(1)
    assert (it_dir / "command_outputs").is_dir()
    ev_dir = ensure_evaluation_dir(paths, 2)
    assert (ev_dir / "screenshots").is_dir()
    assert (ev_dir / "test_results").is_dir()


def test_event_append_and_read_roundtrip(tmp_path: Path) -> None:
    paths = create_run(tmp_path / ".runs", run_id="run-evt")
    events = [
        RunEvent(stage=Stage.GOAL_SUBMITTED, quadrant=Quadrant.GOAL, message="got goal"),
        RunEvent(stage=Stage.AGENT_STARTED, quadrant=Quadrant.AGENT, iteration=1),
        RunEvent(stage=Stage.JUDGE_FAILED, quadrant=Quadrant.JUDGE, iteration=1),
    ]
    for event in events:
        append_event(paths, event)
    loaded = read_events(paths)
    assert [e.stage for e in loaded] == [e.stage for e in events]
    assert loaded[1].iteration == 1


def test_state_save_and_resume(tmp_path: Path) -> None:
    runs_dir = tmp_path / ".runs"
    paths = create_run(runs_dir, run_id="resume-me")
    state = RunState(run_id="resume-me", workspace=str(tmp_path))
    state.original_goal = "do the thing"
    state.phase = RunPhase.AGENT_RUNNING
    state.iteration = 3
    state.set_quadrant("agent", QuadrantStatus.RUNNING)
    save_state(paths, state)

    reopened = open_run(runs_dir, "resume-me")
    loaded = load_state(reopened)
    assert loaded is not None
    assert loaded.original_goal == "do the thing"
    assert loaded.phase == RunPhase.AGENT_RUNNING
    assert loaded.iteration == 3
    assert loaded.quadrant_status["agent"] == QuadrantStatus.RUNNING


def test_load_state_missing_returns_none(tmp_path: Path) -> None:
    paths = create_run(tmp_path / ".runs", run_id="empty")
    assert load_state(paths) is None


def test_command_record_audit(tmp_path: Path) -> None:
    paths = create_run(tmp_path / ".runs", run_id="cmd")
    it_dir = ensure_iteration_dir(paths, 1)
    record = CommandRecord(
        command="echo hi",
        working_dir=str(tmp_path),
        start_time="t0",
        end_time="t1",
        exit_code=0,
        stdout="hi\n",
        stderr="",
    )
    record_command(it_dir / "tool_calls.jsonl", record)
    text = (it_dir / "tool_calls.jsonl").read_text(encoding="utf-8")
    assert "echo hi" in text
    assert '"exit_code": 0' in text


async def test_event_bus_delivers_to_sync_and_async_listeners() -> None:
    bus = EventBus()
    received: list[str] = []

    def sync_listener(event: RunEvent) -> None:
        received.append(f"sync:{event.stage.value}")

    async def async_listener(event: RunEvent) -> None:
        received.append(f"async:{event.stage.value}")

    bus.subscribe(sync_listener)
    unsub = bus.subscribe(async_listener)
    await bus.emit(RunEvent(stage=Stage.GOAL_SUBMITTED))
    assert "sync:goal_submitted" in received
    assert "async:goal_submitted" in received

    unsub()
    received.clear()
    await bus.emit(RunEvent(stage=Stage.FINAL_SUCCESS))
    assert received == ["sync:final_success"]


async def test_event_bus_isolates_listener_exceptions() -> None:
    bus = EventBus()
    hits: list[str] = []

    def boom(event: RunEvent) -> None:
        raise RuntimeError("listener blew up")

    def good(event: RunEvent) -> None:
        hits.append("ok")

    bus.subscribe(boom)
    bus.subscribe(good)
    await bus.emit(RunEvent(stage=Stage.LOG))  # must not raise
    assert hits == ["ok"]


def test_tool_call_record_model() -> None:
    record = ToolCallRecord(tool="shell", arguments={"command": "ls"}, ok=True, content="files")
    dumped = record.model_dump(mode="json")
    assert dumped["tool"] == "shell"
    assert dumped["arguments"] == {"command": "ls"}
