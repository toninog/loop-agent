"""Orchestration events and a small async event bus.

These events are distinct from the vendored ``deltaflow_agent`` ``AgentEvent``s:
they describe the lifecycle of a *run* (goal -> evaluate -> agent -> judge ->
loop) and are consumed by the TUI, the persistence layer, and the Telegram
notifier. Every stage the orchestrator passes through is represented here so the
same event stream drives the UI, the audit log, and notifications.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from enum import StrEnum
from inspect import isawaitable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Stage(StrEnum):
    """Lifecycle stages. Every value maps to a Telegram-worthy checkpoint."""

    GOAL_SUBMITTED = "goal_submitted"
    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_COMPLETED = "evaluation_completed"
    REQUIRES_CLARIFICATION = "requires_clarification"
    GOAL_APPROVED = "goal_approved"
    GOAL_REJECTED = "goal_rejected"
    AGENT_STARTED = "agent_started"
    AGENT_CHECKPOINT = "agent_checkpoint"
    AGENT_COMPLETED = "agent_completed"
    JUDGE_STARTED = "judge_started"
    JUDGE_PASSED = "judge_passed"
    JUDGE_FAILED = "judge_failed"
    RETRY_STARTED = "retry_started"
    RUN_PAUSED = "run_paused"
    RUN_RESUMED = "run_resumed"
    RUN_CANCELLED = "run_cancelled"
    FINAL_SUCCESS = "final_success"
    FINAL_FAILURE = "final_failure"
    SYSTEM_ERROR = "system_error"
    TELEGRAM_FAILURE = "telegram_failure"
    SYSTEM_STARTED = "system_started"
    LOG = "log"


class Quadrant(StrEnum):
    """The four quadrants plus a system channel."""

    GOAL = "goal"
    GOAL_EVALUATOR = "goal_evaluator"
    AGENT = "agent"
    JUDGE = "judge"
    SYSTEM = "system"


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


class RunEvent(BaseModel):
    """A single orchestration event."""

    model_config = ConfigDict(extra="ignore")

    stage: Stage
    quadrant: Quadrant = Quadrant.SYSTEM
    message: str = ""
    iteration: int | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=_utcnow_iso)


EventListener = Callable[[RunEvent], Awaitable[None] | None]


class EventBus:
    """Fan-out bus delivering :class:`RunEvent`s to sync or async listeners."""

    def __init__(self) -> None:
        self._listeners: list[EventListener] = []

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        """Register a listener and return an unsubscribe callback."""
        self._listeners.append(listener)

        def unsubscribe() -> None:
            with suppress(ValueError):
                self._listeners.remove(listener)

        return unsubscribe

    async def emit(self, event: RunEvent) -> None:
        """Deliver an event to all listeners.

        A listener that raises must never break the bus or the run, so
        exceptions are swallowed (they are surfaced separately as SYSTEM_ERROR
        events by the orchestrator when relevant).
        """
        for listener in list(self._listeners):
            try:
                result = listener(event)
                if isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001 - listener isolation boundary
                continue

    def emit_nowait(self, event: RunEvent) -> None:
        """Emit from a synchronous context, scheduling async delivery if needed."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.emit(event))
            return
        loop.create_task(self.emit(event))


_LLM_LOG_LIMIT = 4000


def _clip(text: str, limit: int = _LLM_LOG_LIMIT) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


async def emit_log(
    bus: EventBus | None,
    quadrant: Quadrant,
    message: str,
    *,
    iteration: int | None = None,
) -> None:
    """Emit a local-only LOG event (shown in the TUI, never sent to Telegram)."""
    if bus is None:
        return
    await bus.emit(
        RunEvent(stage=Stage.LOG, quadrant=quadrant, message=message, iteration=iteration)
    )


async def emit_llm_interaction(
    bus: EventBus | None,
    quadrant: Quadrant,
    *,
    request: str,
    response: str,
    label: str = "llm",
    iteration: int | None = None,
) -> None:
    """Emit an LLM request and response as LOG events for TUI visibility."""
    if bus is None:
        return
    await emit_log(bus, quadrant, f"→ {label} request:\n{_clip(request)}", iteration=iteration)
    await emit_log(bus, quadrant, f"← {label} response:\n{_clip(response)}", iteration=iteration)
