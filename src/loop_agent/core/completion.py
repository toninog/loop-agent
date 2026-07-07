"""Single-turn LLM completion helper over the vendored provider protocol.

The vendored agent loop is built for multi-turn tool use; the Goal Evaluator and
the Judge's reasoning step instead need a single text completion. This helper
drives one provider response and returns the concatenated assistant text plus
any provider error, without ever raising on provider failure (callers decide how
to degrade).
"""

from __future__ import annotations

from dataclasses import dataclass

from loop_agent.vendor.deltaflow_agent.messages import AgentMessage, UserMessage
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderErrorEvent,
    ProviderResponseEndEvent,
    ProviderTextDeltaEvent,
)
from loop_agent.vendor.deltaflow_ai.provider import CancellationToken, ModelProvider


@dataclass(frozen=True, slots=True)
class CompletionResult:
    """Result of a single completion: the text and an optional error string."""

    text: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


async def complete_text(
    provider: ModelProvider,
    *,
    model: str,
    system: str,
    user: str,
    signal: CancellationToken | None = None,
) -> CompletionResult:
    """Run one model turn (no tools) and return the assistant text.

    Never raises on provider errors; the error text is returned on the result so
    callers can retry or surface it in the relevant quadrant.
    """
    messages: list[AgentMessage] = [UserMessage(content=user)]
    text_parts: list[str] = []
    final_text: str | None = None
    error: str | None = None

    try:
        async for event in provider.stream_response(
            model=model,
            system=system,
            messages=messages,
            tools=[],
            signal=signal,
        ):
            if isinstance(event, ProviderTextDeltaEvent):
                text_parts.append(event.delta)
            elif isinstance(event, ProviderResponseEndEvent):
                final_text = event.message.content
            elif isinstance(event, ProviderErrorEvent):
                error = event.message
    except Exception as exc:  # noqa: BLE001 - provider isolation boundary
        error = f"{type(exc).__name__}: {exc}"

    text = final_text if final_text else "".join(text_parts)
    return CompletionResult(text=text, error=error)
