"""Bidirectional Telegram bot: receives messages via long-polling in a dedicated thread.

Runs in its own daemon thread with a private asyncio event loop so it is NEVER
blocked by Textual's main loop or the orchestrator workers. Incoming messages
are dispatched to callbacks which can safely read app state (atomic in CPython)
and enqueue work via thread-safe queues. Replies are sent immediately from the
listener's own loop.

Commands: /status, /pause, /resume, /cancel, /help
Regular messages: routed to clarification, agent, or goal input.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

import httpx

from loop_agent.core.config import TelegramConfig


@dataclass(slots=True)
class TelegramMessage:
    """A received Telegram message."""

    text: str
    chat_id: str
    message_id: int
    from_user: str = ""


# Callbacks the listener invokes on incoming messages.
@dataclass(slots=True)
class TelegramInputHandlers:
    """Handlers for bidirectional Telegram interaction."""

    on_message: Callable[[TelegramMessage], Awaitable[None]] | None = None
    on_command: Callable[[str, TelegramMessage], Awaitable[None]] | None = None


class TelegramListener:
    """Long-polls Telegram /getUpdates in a dedicated daemon thread.

    The thread owns its own asyncio event loop so it never contends with
    Textual or the orchestrator. Handlers are awaited on that private loop.
    Only processes messages from the configured ``chat_id``.
    """

    def __init__(
        self,
        config: TelegramConfig,
        *,
        handlers: TelegramInputHandlers,
        env: dict[str, str] | None = None,
    ) -> None:
        self._config = config
        self._handlers = handlers
        self._env = env
        self._running = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._offset: int = 0

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Start the polling loop in a dedicated daemon thread."""
        if self._running:
            return
        token = self._config.bot_token(self._env)
        chat_id = self._config.chat_id(self._env)
        if not self._config.enabled or not token or not chat_id:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._thread_main,
            args=(token, chat_id),
            daemon=True,
            name="telegram-listener",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the polling loop and its thread."""
        self._running = False
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)

    def _thread_main(self, token: str, chat_id: str) -> None:
        """Entry point for the dedicated thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._poll_loop(token, chat_id))
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._loop.close()
            self._loop = None

    async def _flush_pending(self, client: httpx.AsyncClient, url: str) -> None:
        """Discard all pending updates so we only see messages sent after now."""
        with suppress(Exception):
            resp = await client.get(url, params={"offset": -1, "limit": 1, "timeout": 0})
            if resp.status_code == 200:
                data = resp.json()
                results = data.get("result", [])
                if results:
                    self._offset = results[-1]["update_id"] + 1

    async def _poll_loop(self, token: str, chat_id: str) -> None:
        """Long-poll /getUpdates and dispatch messages."""
        base_url = self._config.api_base_url.rstrip("/")
        url = f"{base_url}/bot{token}/getUpdates"
        poll_timeout = 30.0

        async with httpx.AsyncClient(timeout=poll_timeout + 10) as client:
            # Discard any pending updates from before this session so we only
            # process messages sent AFTER the listener started.
            await self._flush_pending(client, url)
            self._log("Telegram listener polling started (offset=%d)", self._offset)

            while self._running:
                try:
                    response = await client.get(
                        url,
                        params={
                            "offset": self._offset,
                            "timeout": int(poll_timeout),
                            "allowed_updates": '["message"]',
                        },
                    )
                    if response.status_code != 200:
                        self._log("Poll returned status %d", response.status_code)
                        await asyncio.sleep(5.0)
                        continue

                    data = response.json()
                    if not data.get("ok"):
                        self._log("Poll response not ok: %s", data)
                        await asyncio.sleep(5.0)
                        continue

                    for update in data.get("result", []):
                        self._offset = update["update_id"] + 1
                        msg = update.get("message")
                        if msg is None:
                            continue
                        msg_chat_id = str(msg.get("chat", {}).get("id", ""))
                        if msg_chat_id != chat_id:
                            self._log(
                                "Ignored msg from chat %s (expected %s)",
                                msg_chat_id, chat_id,
                            )
                            continue
                        text = msg.get("text", "").strip()
                        if not text:
                            continue
                        self._log("Received: %r from %s", text, msg_chat_id)
                        telegram_msg = TelegramMessage(
                            text=text,
                            chat_id=msg_chat_id,
                            message_id=msg.get("message_id", 0),
                            from_user=msg.get("from", {}).get("first_name", ""),
                        )
                        await self._dispatch(telegram_msg)

                except asyncio.CancelledError:
                    break
                except Exception as exc:  # noqa: BLE001 - listener must never crash
                    self._log("Poll error: %s", exc)
                    await asyncio.sleep(5.0)

    def _log(self, fmt: str, *args: object) -> None:
        """Write a debug line to telegram_listener.log in the CWD."""
        import datetime  # noqa: PLC0415

        line = f"[{datetime.datetime.now(datetime.UTC).isoformat()}] {fmt % args}\n"
        with suppress(Exception), open("telegram_listener.log", "a") as f:
            f.write(line)

    async def _dispatch(self, msg: TelegramMessage) -> None:
        """Route a received message to the appropriate handler."""
        text = msg.text

        # Commands start with /
        if text.startswith("/") and self._handlers.on_command:
            command = text.split()[0].lower().lstrip("/")
            self._log("Dispatching command: /%s", command)
            try:
                await self._handlers.on_command(command, msg)
                self._log("Command /%s handled OK", command)
            except Exception as exc:  # noqa: BLE001
                self._log("Command /%s handler error: %s", command, exc)
            return

        # Regular messages
        if self._handlers.on_message:
            self._log("Dispatching message: %r", text[:50])
            try:
                await self._handlers.on_message(msg)
                self._log("Message handled OK")
            except Exception as exc:  # noqa: BLE001
                self._log("Message handler error: %s", exc)


async def send_telegram_message(
    config: TelegramConfig,
    text: str,
    *,
    env: dict[str, str] | None = None,
) -> bool:
    """Send a message to the configured Telegram chat. Returns True on success."""
    token = config.bot_token(env)
    chat_id = config.chat_id(env)
    if not token or not chat_id:
        return False
    base = config.api_base_url.rstrip("/")
    url = f"{base}/bot{token}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json={"chat_id": chat_id, "text": text})
            return resp.status_code == 200
    except Exception as exc:  # noqa: BLE001 - must not crash the listener
        # Log to file for diagnostics.
        with suppress(Exception):
            import datetime  # noqa: PLC0415

            with open("telegram_listener.log", "a") as f:
                f.write(
                    f"[{datetime.datetime.now(datetime.UTC).isoformat()}] "
                    f"send_telegram_message error: {exc}\n"
                )
        return False
