"""Provider protocol for Deltaflow model adapters."""
from __future__ import annotations


from collections.abc import AsyncIterator
from typing import Protocol

from loop_agent.vendor.deltaflow_agent.messages import AgentMessage
from loop_agent.vendor.deltaflow_agent.tools import AgentTool
from loop_agent.vendor.deltaflow_ai.events import ProviderEvent


class CancellationToken(Protocol):
    """Minimal cancellation interface accepted by providers."""

    def is_cancelled(self) -> bool:
        """Return whether the current stream should stop."""
        ...


class ModelProvider(Protocol):
    """Provider-neutral interface for streaming model responses."""

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one model response as Deltaflow provider events."""
        ...
