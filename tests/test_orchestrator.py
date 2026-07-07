"""Tests for the orchestrator (Ralph loop), limits, and wiring."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from loop_agent.core.config import AppConfig, TelegramConfig, ToolPermissions
from loop_agent.core.limits import LimitTracker
from loop_agent.core.orchestrator import Orchestrator
from loop_agent.core.persistence import create_run, read_events
from loop_agent.core.run_state import RunPhase
from loop_agent.integrations.telegram import TelegramNotifier
from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage
from loop_agent.vendor.deltaflow_agent.tools import ToolCall
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

SPEC_JSON = {
    "original_goal": "make greeting file",
    "normalized_goal": "Create greeting.txt containing 'hello'",
    "constraints": [],
    "success_criteria": ["greeting.txt exists with 'hello'"],
    "evidence_required": ["file contents"],
    "expected_artifacts": ["greeting.txt"],
    "validation_plan": ["read greeting.txt"],
    "end_state": "file present",
    "assumptions": [],
    "risks": [],
    "tools_likely_needed": ["file_edit"],
    "requires_user_clarification": False,
    "clarifying_questions": [],
}
PASS_REPORT = {"status": "pass", "summary": "verified", "confidence": "high"}
FAIL_REPORT = {
    "status": "fail",
    "summary": "missing",
    "failures": ["greeting.txt missing"],
    "required_fixes": ["create greeting.txt"],
    "confidence": "high",
}


def _stream(content: str) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(message=AssistantMessage(content=content)),
    ]


def _tool_stream(name: str, args: dict[str, Any]) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(
            message=AssistantMessage(
                content="", tool_calls=[ToolCall(id="t1", name=name, arguments=args)]
            )
        ),
    ]


def _config(max_iterations: int = 5, max_consecutive_failures: int = 3) -> AppConfig:
    config = AppConfig()
    config.agent.tools = ToolPermissions(file_edit=True, shell=False)
    config.agent.limits.max_iterations = max_iterations
    config.agent.limits.max_consecutive_failures = max_consecutive_failures
    config.judge.tools = ToolPermissions(pytest=False, file_edit=False, shell=False)
    return config


def _orch(tmp_path: Path, *, config: AppConfig, agent_streams, judge_streams, **kw):
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    paths = create_run(tmp_path / ".runs")
    return Orchestrator(
        config,
        workspace=workspace,
        paths=paths,
        goal_evaluator_provider=FakeProvider(streams=[_stream(json.dumps(SPEC_JSON))]),
        agent_provider=FakeProvider(streams=agent_streams),
        judge_provider=FakeProvider(streams=judge_streams),
        **kw,
    )


def _stages(paths) -> list[str]:
    return [e.stage.value for e in read_events(paths)]


async def test_full_pass_run(tmp_path: Path) -> None:
    orch = _orch(
        tmp_path,
        config=_config(),
        agent_streams=[
            _tool_stream("write_file", {"path": "greeting.txt", "content": "hello"}),
            _stream("Created greeting.txt with hello."),
        ],
        judge_streams=[_stream(json.dumps(PASS_REPORT))],
    )
    state = await orch.execute("make a greeting file")
    assert state.phase == RunPhase.PASSED
    assert state.final_status == "success"
    assert (Path(state.workspace) / "greeting.txt").read_text() == "hello"
    stages = _stages(orch._paths)
    for expected in [
        "goal_submitted",
        "evaluation_started",
        "evaluation_completed",
        "goal_approved",
        "agent_started",
        "agent_completed",
        "judge_started",
        "judge_passed",
        "final_success",
    ]:
        assert expected in stages


async def test_retry_then_pass(tmp_path: Path) -> None:
    orch = _orch(
        tmp_path,
        config=_config(),
        agent_streams=[_stream("attempt 1"), _stream("attempt 2 with fix")],
        judge_streams=[_stream(json.dumps(FAIL_REPORT)), _stream(json.dumps(PASS_REPORT))],
    )
    state = await orch.execute("make a greeting file")
    assert state.phase == RunPhase.PASSED
    assert state.iteration == 2
    stages = _stages(orch._paths)
    assert "judge_failed" in stages
    assert "retry_started" in stages
    assert stages.index("judge_failed") < stages.index("judge_passed")


async def test_consecutive_failure_breaker(tmp_path: Path) -> None:
    orch = _orch(
        tmp_path,
        config=_config(max_iterations=10, max_consecutive_failures=2),
        agent_streams=[_stream("a1"), _stream("a2"), _stream("a3")],
        judge_streams=[
            _stream(json.dumps(FAIL_REPORT)),
            _stream(json.dumps(FAIL_REPORT)),
            _stream(json.dumps(FAIL_REPORT)),
        ],
    )
    state = await orch.execute("make a greeting file")
    assert state.phase == RunPhase.FAILED
    assert state.final_status == "limit_reached"
    assert state.consecutive_failures == 2
    assert "final_failure" in _stages(orch._paths)


async def test_iteration_limit(tmp_path: Path) -> None:
    orch = _orch(
        tmp_path,
        config=_config(max_iterations=1),
        agent_streams=[_stream("a1")],
        judge_streams=[_stream(json.dumps(FAIL_REPORT))],
    )
    state = await orch.execute("make a greeting file")
    assert state.phase == RunPhase.FAILED
    assert state.final_status == "limit_reached"
    assert state.iteration == 1


async def test_cancellation_stops_before_agent(tmp_path: Path) -> None:
    orch = _orch(
        tmp_path,
        config=_config(),
        agent_streams=[_stream("should not run")],
        judge_streams=[_stream(json.dumps(PASS_REPORT))],
    )
    orch.cancel()
    state = await orch.execute("make a greeting file")
    assert state.phase == RunPhase.CANCELLED
    assert state.final_status == "cancelled"


async def test_clarification_without_gate_fails(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = create_run(tmp_path / ".runs")
    clarify_spec = dict(SPEC_JSON)
    clarify_spec["requires_user_clarification"] = True
    clarify_spec["clarifying_questions"] = ["Which framework?"]
    orch = Orchestrator(
        _config(),
        workspace=workspace,
        paths=paths,
        goal_evaluator_provider=FakeProvider(streams=[_stream(json.dumps(clarify_spec))]),
        agent_provider=FakeProvider(streams=[]),
        judge_provider=FakeProvider(streams=[]),
    )
    state = await orch.execute("do something vague")
    assert state.phase == RunPhase.FAILED
    assert state.final_status == "needs_clarification"
    assert "requires_clarification" in _stages(paths)


async def test_telegram_notifications_fire(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = create_run(tmp_path / ".runs")
    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "1"},
        send_func=sender,
    )
    orch = Orchestrator(
        _config(),
        workspace=workspace,
        paths=paths,
        notifier=notifier,
        goal_evaluator_provider=FakeProvider(streams=[_stream(json.dumps(SPEC_JSON))]),
        agent_provider=FakeProvider(streams=[_stream("done")]),
        judge_provider=FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))]),
    )
    await orch.execute("make a greeting file")
    stages_sent = {p["text"].split("\n")[0] for p in sent}
    assert any("goal_submitted" in s for s in stages_sent)
    assert any("final_success" in s for s in stages_sent)


async def test_pause_and_resume_gate() -> None:
    from loop_agent.core.config import AppConfig as _AppConfig

    workspace = Path(".")
    paths = create_run(Path(".runs_test_tmp"))
    try:
        orch = Orchestrator(
            _AppConfig(),
            workspace=workspace,
            paths=paths,
            goal_evaluator_provider=FakeProvider(streams=[]),
            agent_provider=FakeProvider(streams=[]),
            judge_provider=FakeProvider(streams=[]),
        )
        orch.pause()
        assert orch.is_paused is True
        waiter = asyncio.create_task(orch._wait_if_paused())
        await asyncio.sleep(0.05)
        assert not waiter.done()  # blocked while paused
        orch.resume()
        assert orch.is_paused is False
        await asyncio.wait_for(waiter, timeout=1.0)
        stages = _stages(paths)
        assert "run_paused" in stages
        assert "run_resumed" in stages
    finally:
        import shutil

        shutil.rmtree(".runs_test_tmp", ignore_errors=True)


async def test_llm_interactions_logged_but_not_telegrammed(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = create_run(tmp_path / ".runs")
    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "1"},
        send_func=sender,
    )
    orch = Orchestrator(
        _config(),
        workspace=workspace,
        paths=paths,
        notifier=notifier,
        goal_evaluator_provider=FakeProvider(streams=[_stream(json.dumps(SPEC_JSON))]),
        agent_provider=FakeProvider(streams=[_stream("done")]),
        judge_provider=FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))]),
    )
    await orch.execute("make a greeting file")

    events = read_events(orch._paths)
    log_quadrants = {e.quadrant.value for e in events if e.stage.value == "log"}
    # LLM interactions surfaced for evaluator, agent, and judge.
    assert {"goal_evaluator", "agent", "judge"} <= log_quadrants
    log_messages = [e.message for e in events if e.stage.value == "log"]
    assert any("evaluator attempt 1 request" in m for m in log_messages)
    assert any("judge attempt 1 response" in m for m in log_messages)
    # None of the LOG events were pushed to Telegram.
    sent_texts = "\n".join(p["text"] for p in sent)
    assert "request:" not in sent_texts
    assert "assistant:" not in sent_texts


def test_limit_tracker_reasons() -> None:
    from loop_agent.core.config import LoopLimits

    clock = {"t": 1000.0}
    tracker = LimitTracker(LoopLimits(max_iterations=2), time_source=lambda: clock["t"])
    assert tracker.exceeded_reason() is None
    tracker.record_iteration()
    tracker.record_iteration()
    assert "iterations" in (tracker.exceeded_reason() or "")

    tracker2 = LimitTracker(
        LoopLimits(max_runtime_minutes=1, max_iterations=0), time_source=lambda: clock["t"]
    )
    clock["t"] = 1000.0 + 61
    assert "runtime" in (tracker2.exceeded_reason() or "")


async def test_continue_goal_after_completion(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    orch = _orch(
        tmp_path,
        config=_config(),
        agent_streams=[_stream("first task done")],
        judge_streams=[_stream(json.dumps(PASS_REPORT))],
    )
    state = await orch.execute("make a greeting file")
    assert state.phase == RunPhase.PASSED
    first_iteration = state.iteration

    # Now continue with a follow-up task, reusing the same orchestrator/run.
    # Need fresh streams for the continuation loop.
    orch._agent_provider = FakeProvider(streams=[_stream("follow-up done")])
    orch._judge_provider = FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))])
    state2 = await orch.continue_goal("now also add a farewell.txt")
    assert state2.phase == RunPhase.PASSED
    assert state2.iteration > first_iteration
    stages = _stages(orch._paths)
    # The follow-up should have triggered another agent/judge cycle.
    assert stages.count("agent_started") >= 2
    assert stages.count("judge_passed") >= 2


def test_queue_agent_message(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = create_run(tmp_path / ".runs")
    orch = Orchestrator(
        _config(),
        workspace=workspace,
        paths=paths,
        goal_evaluator_provider=FakeProvider(streams=[]),
        agent_provider=FakeProvider(streams=[]),
        judge_provider=FakeProvider(streams=[]),
    )
    # No active agent yet -> message is not queued.
    assert orch.queue_agent_message("status?") is False

    class _StubRunner:
        def __init__(self) -> None:
            self.steered: list[str] = []

        def steer(self, text: str) -> None:
            self.steered.append(text)

    stub = _StubRunner()
    orch._runner = stub  # type: ignore[assignment]
    assert orch.queue_agent_message("give me a status update") is True
    assert stub.steered == ["give me a status update"]
