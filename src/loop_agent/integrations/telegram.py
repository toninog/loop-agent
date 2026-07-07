"""Telegram notifier.

Design guarantees:
- Every notification attempt is recorded to ``telegram/notifications.jsonl`` in
  the run directory (when a run path is available), whether or not it is sent.
- Sending is skipped cleanly when Telegram is disabled or credentials are
  missing (recorded with a ``skipped_reason``).
- A send failure NEVER raises and NEVER crashes the run: it is logged locally
  and reported via the optional ``on_failure`` callback so the orchestrator can
  surface a ``TELEGRAM_FAILURE`` event.
- The ``LOG`` and ``TELEGRAM_FAILURE`` stages are recorded locally only and are
  never sent (the latter avoids a notify-about-notify loop when Telegram is the
  thing that is broken).
- Bot tokens are never written to the audit log.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from inspect import isawaitable
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from loop_agent.core.config import TelegramConfig
from loop_agent.core.events import RunEvent, Stage
from loop_agent.core.persistence import RunPaths, append_jsonl

# Only these "major" lifecycle stages are sent to Telegram. Granular activity
# (per-tool AGENT_CHECKPOINT, verbose LOG, and TELEGRAM_FAILURE itself) is shown
# in the TUI and persisted, but never transmitted -- so the channel stays to
# meaningful state changes rather than every tool call.
_NOTIFY_STAGES: frozenset[Stage] = frozenset(
    {
        Stage.SYSTEM_STARTED,
        Stage.GOAL_SUBMITTED,
        Stage.EVALUATION_STARTED,
        Stage.EVALUATION_COMPLETED,
        Stage.REQUIRES_CLARIFICATION,
        Stage.GOAL_APPROVED,
        Stage.GOAL_REJECTED,
        Stage.AGENT_STARTED,
        Stage.AGENT_COMPLETED,
        Stage.JUDGE_STARTED,
        Stage.JUDGE_PASSED,
        Stage.JUDGE_FAILED,
        Stage.RETRY_STARTED,
        Stage.RUN_PAUSED,
        Stage.RUN_RESUMED,
        Stage.RUN_CANCELLED,
        Stage.FINAL_SUCCESS,
        Stage.FINAL_FAILURE,
        Stage.SYSTEM_ERROR,
    }
)

SendFunc = Callable[[str, dict[str, Any], float], Awaitable[None]]
FailureCallback = Callable[["NotificationRecord"], Awaitable[None] | None]


class NotificationRecord(BaseModel):
    """Audit record for a single notification attempt."""

    model_config = ConfigDict(extra="ignore")

    stage: str
    message: str
    sent: bool = False
    skipped_reason: str | None = None
    error: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


async def _default_send(url: str, payload: dict[str, Any], timeout_seconds: float) -> None:
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()


class TelegramNotifier:
    """Sends run notifications to Telegram, degrading gracefully on any failure."""

    def __init__(
        self,
        config: TelegramConfig,
        *,
        paths: RunPaths | None = None,
        env: Mapping[str, str] | None = None,
        send_func: SendFunc | None = None,
        on_failure: FailureCallback | None = None,
    ) -> None:
        self._config = config
        self._paths = paths
        self._env = env
        self._send = send_func or _default_send
        self._on_failure = on_failure

    async def notify(
        self,
        stage: Stage | str,
        message: str,
        *,
        data: dict[str, Any] | None = None,
    ) -> NotificationRecord:
        """Record and (when possible) send a notification. Never raises."""
        stage_value = stage.value if isinstance(stage, Stage) else str(stage)
        record = NotificationRecord(stage=stage_value, message=message)

        skip = self._skip_reason(stage)
        if skip is not None:
            record.skipped_reason = skip
            self._record(record)
            return record

        text = self._format(stage_value, message, data)
        try:
            token = self._config.bot_token(self._env)
            chat_id = self._config.chat_id(self._env)
            url = f"{self._config.api_base_url.rstrip('/')}/bot{token}/sendMessage"
            payload = {"chat_id": chat_id, "text": text}
            await self._send(url, payload, self._config.timeout_seconds)
            record.sent = True
        except Exception as exc:  # noqa: BLE001 - telegram must never crash the run
            record.error = f"{type(exc).__name__}: {exc}"

        self._record(record)
        if record.error is not None and self._on_failure is not None:
            try:
                result = self._on_failure(record)
                if isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001 - failure callback isolation
                pass
        return record

    async def handle_event(self, event: RunEvent) -> None:
        """Bus listener: turn a :class:`RunEvent` into a notification."""
        await self.notify(event.stage, event.message or event.stage.value, data=event.data)

    async def validate(self, message: str | None = None) -> NotificationRecord:
        """Validate Telegram configuration and send a startup message.

        Returns a :class:`NotificationRecord` describing the outcome:
        - ``sent=True`` when a message was delivered (Telegram is live);
        - ``skipped_reason`` set when disabled or credentials are missing;
        - ``error`` set when a send was attempted but failed (never raises).
        """
        text = message or "Loop-Agent started — Telegram notifications are live."
        return await self.notify(Stage.SYSTEM_STARTED, text)

    def _skip_reason(self, stage: Stage | str) -> str | None:
        if isinstance(stage, Stage) and stage not in _NOTIFY_STAGES:
            return "not a major stage"
        if not self._config.enabled:
            return "disabled"
        if self._config.bot_token(self._env) is None:
            return "missing_bot_token"
        if self._config.chat_id(self._env) is None:
            return "missing_chat_id"
        return None

    def _format(self, stage: str, message: str, data: dict[str, Any] | None) -> str:
        header = f"[loop-agent] {stage}"
        body = message.strip()
        text = f"{header}\n{body}" if body else header
        if data:
            iteration = data.get("iteration")
            if iteration is not None:
                text += f"\niteration: {iteration}"
        return text

    def _record(self, record: NotificationRecord) -> None:
        if self._paths is None:
            return
        with suppress(Exception):
            append_jsonl(self._paths.notifications_jsonl, record.model_dump(mode="json"))
