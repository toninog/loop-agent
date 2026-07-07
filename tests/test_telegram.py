"""Tests for the non-crashing Telegram notifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loop_agent.core.config import TelegramConfig
from loop_agent.core.events import Stage
from loop_agent.core.persistence import create_run, read_jsonl
from loop_agent.integrations.telegram import TelegramNotifier


def _paths(tmp_path: Path):
    return create_run(tmp_path / ".runs", run_id="tg")


async def test_disabled_is_logged_only(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    sent: list[Any] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    notifier = TelegramNotifier(TelegramConfig(enabled=False), paths=paths, send_func=sender)
    record = await notifier.notify(Stage.GOAL_SUBMITTED, "hi")
    assert record.sent is False
    assert record.skipped_reason == "disabled"
    assert sent == []
    logged = read_jsonl(paths.notifications_jsonl)
    assert len(logged) == 1
    assert logged[0]["stage"] == "goal_submitted"


async def test_missing_credentials_skips(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={},  # no token/chat id
    )
    record = await notifier.notify(Stage.AGENT_STARTED, "go")
    assert record.sent is False
    assert record.skipped_reason == "missing_bot_token"


async def test_successful_send(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    captured: list[tuple[str, dict[str, Any]]] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        captured.append((url, payload))

    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"},
        send_func=sender,
    )
    record = await notifier.notify(Stage.FINAL_SUCCESS, "done", data={"iteration": 2})
    assert record.sent is True
    assert record.error is None
    url, payload = captured[0]
    assert "/bottok/sendMessage" in url
    assert payload["chat_id"] == "42"
    assert "final_success" in payload["text"]
    assert "iteration: 2" in payload["text"]


async def test_send_failure_never_raises_and_reports(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    failures: list[str] = []

    async def failing_sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        raise RuntimeError("network down")

    def on_failure(record: Any) -> None:
        failures.append(record.error or "")

    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"},
        send_func=failing_sender,
        on_failure=on_failure,
    )
    record = await notifier.notify(Stage.JUDGE_FAILED, "nope")  # must not raise
    assert record.sent is False
    assert record.error is not None
    assert "network down" in record.error
    assert failures and "network down" in failures[0]
    # Still recorded locally.
    logged = read_jsonl(paths.notifications_jsonl)
    assert logged[-1]["error"] is not None


async def test_granular_stages_are_not_sent(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    sent: list[Any] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"},
        send_func=sender,
    )
    # Granular / verbose stages must NOT be transmitted.
    for stage in (Stage.AGENT_CHECKPOINT, Stage.LOG, Stage.TELEGRAM_FAILURE):
        record = await notifier.notify(stage, "noise")
        assert record.sent is False
        assert record.skipped_reason == "not a major stage"
    assert sent == []


async def test_major_stages_are_sent(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    sent: list[Any] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"},
        send_func=sender,
    )
    for stage in (
        Stage.SYSTEM_STARTED,
        Stage.GOAL_SUBMITTED,
        Stage.EVALUATION_COMPLETED,
        Stage.GOAL_APPROVED,
        Stage.AGENT_STARTED,
        Stage.AGENT_COMPLETED,
        Stage.JUDGE_PASSED,
        Stage.JUDGE_FAILED,
        Stage.FINAL_SUCCESS,
    ):
        record = await notifier.notify(stage, "major")
        assert record.sent is True
    assert len(sent) == 9


async def test_validate_sends_startup_message(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    sent: list[dict[str, Any]] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    notifier = TelegramNotifier(
        TelegramConfig(enabled=True),
        paths=paths,
        env={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"},
        send_func=sender,
    )
    record = await notifier.validate()
    assert record.sent is True
    assert record.stage == "system_started"
    assert "system_started" in sent[0]["text"]


async def test_validate_reports_disabled(tmp_path: Path) -> None:
    notifier = TelegramNotifier(TelegramConfig(enabled=False), paths=_paths(tmp_path))
    record = await notifier.validate()
    assert record.sent is False
    assert record.skipped_reason == "disabled"


async def test_validate_reports_missing_credentials(tmp_path: Path) -> None:
    notifier = TelegramNotifier(TelegramConfig(enabled=True), paths=_paths(tmp_path), env={})
    record = await notifier.validate()
    assert record.sent is False
    assert record.skipped_reason == "missing_bot_token"


async def test_teardown_prevents_duplicate_notifications(tmp_path: Path) -> None:
    """After teardown, the old notifier no longer receives events from the bus."""
    from loop_agent.core.events import EventBus, Quadrant, RunEvent

    bus = EventBus()
    paths = _paths(tmp_path)
    sent: list[dict[str, Any]] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"}

    # Simulate first orchestrator subscribing a notifier.
    notifier1 = TelegramNotifier(
        TelegramConfig(enabled=True), paths=paths, env=env, send_func=sender
    )
    unsub1 = bus.subscribe(notifier1.handle_event)

    # Simulate second orchestrator subscribing a new notifier (as run_goal does).
    notifier2 = TelegramNotifier(
        TelegramConfig(enabled=True), paths=paths, env=env, send_func=sender
    )
    unsub2 = bus.subscribe(notifier2.handle_event)

    # Without teardown: emitting one event would trigger BOTH notifiers.
    await bus.emit(
        RunEvent(stage=Stage.EVALUATION_COMPLETED, quadrant=Quadrant.GOAL_EVALUATOR, message="x")
    )
    assert len(sent) == 2  # duplicate!

    sent.clear()
    # Now unsubscribe the first (simulating teardown before creating second).
    unsub1()
    await bus.emit(
        RunEvent(stage=Stage.EVALUATION_COMPLETED, quadrant=Quadrant.GOAL_EVALUATOR, message="y")
    )
    assert len(sent) == 1  # no duplicate


async def test_orchestrator_teardown_unsubscribes(tmp_path: Path) -> None:
    """Orchestrator.teardown() removes its listeners from the shared bus."""
    import json

    from loop_agent.core.config import AppConfig, ToolPermissions
    from loop_agent.core.events import EventBus, Quadrant, RunEvent
    from loop_agent.core.orchestrator import Orchestrator
    from loop_agent.core.persistence import create_run
    from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

    bus = EventBus()
    paths = create_run(tmp_path / ".runs")
    env = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"}

    sent: list[dict[str, Any]] = []

    async def sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent.append(payload)

    config = AppConfig()
    config.telegram.enabled = True
    config.agent.tools = ToolPermissions(file_edit=True, shell=False)
    config.judge.tools = ToolPermissions(pytest=False, file_edit=False, shell=False)

    notifier = TelegramNotifier(
        config.telegram, paths=paths, env=env, send_func=sender
    )
    workspace = tmp_path / "ws"
    workspace.mkdir()

    spec_json = {
        "original_goal": "test",
        "normalized_goal": "test",
        "constraints": [],
        "success_criteria": ["done"],
        "evidence_required": [],
        "expected_artifacts": [],
        "validation_plan": [],
        "end_state": "done",
        "assumptions": [],
        "risks": [],
        "tools_likely_needed": [],
        "requires_user_clarification": False,
        "clarifying_questions": [],
    }

    from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage
    from loop_agent.vendor.deltaflow_ai.events import (
        ProviderResponseEndEvent,
        ProviderResponseStartEvent,
    )

    def _stream(content: str):
        return [
            ProviderResponseStartEvent(model="fake"),
            ProviderResponseEndEvent(message=AssistantMessage(content=content)),
        ]

    orch = Orchestrator(
        config,
        workspace=workspace,
        paths=paths,
        bus=bus,
        notifier=notifier,
        env=env,
        goal_evaluator_provider=FakeProvider(streams=[_stream(json.dumps(spec_json))]),
        agent_provider=FakeProvider(streams=[_stream("done")]),
        judge_provider=FakeProvider(
            streams=[_stream(json.dumps({"status": "pass", "summary": "ok", "confidence": "high"}))]
        ),
    )

    # Bus should have the orchestrator's listeners.
    assert len(bus._listeners) == 2  # _persist_event + notifier.handle_event

    orch.teardown()

    # After teardown, no orchestrator listeners remain on the bus.
    assert len(bus._listeners) == 0

    # Emitting an event should NOT trigger the notifier.
    await bus.emit(
        RunEvent(stage=Stage.EVALUATION_COMPLETED, quadrant=Quadrant.GOAL_EVALUATOR, message="z")
    )
    assert len(sent) == 0
