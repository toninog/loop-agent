"""Build a vendored :class:`ModelProvider` from a per-quadrant :class:`ModelConfig`.

Real providers read their API key from the environment variable named by
``model.api_key_env`` (the key value itself is never stored in config). The
``fake`` provider is intended for tests/offline dry-runs.

Note: the vendored OpenAI-compatible adapter forwards ``reasoning_effort`` but
not ``temperature``/``max_tokens`` (they are accepted in config for forward
compatibility and documented as a known limitation).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from loop_agent.core.config import ModelConfig
from loop_agent.vendor.deltaflow_ai.anthropic import AnthropicProvider
from loop_agent.vendor.deltaflow_ai.env import (
    DEFAULT_ANTHROPIC_BASE_URL,
    DEFAULT_OPENAI_COMPATIBLE_BASE_URL,
    AnthropicConfig,
    OpenAICompatibleConfig,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider
from loop_agent.vendor.deltaflow_ai.openai_compatible import OpenAICompatibleProvider
from loop_agent.vendor.deltaflow_ai.provider import ModelProvider


class ProviderConfigError(RuntimeError):
    """Raised when a provider cannot be built (e.g. missing API key)."""


def build_provider(
    model: ModelConfig,
    *,
    env: Mapping[str, str] | None = None,
) -> ModelProvider:
    """Construct a provider for ``model`` using credentials from ``env``."""
    source = env if env is not None else os.environ
    provider = model.provider

    if provider == "fake":
        return FakeProvider(streams=[])

    if provider in ("openai", "openai_compatible"):
        api_key = source.get(model.api_key_env)
        if not api_key:
            raise ProviderConfigError(
                f"Missing API key: environment variable {model.api_key_env!r} is not set."
            )
        openai_config = OpenAICompatibleConfig(
            api_key=api_key,
            base_url=(model.base_url or DEFAULT_OPENAI_COMPATIBLE_BASE_URL).rstrip("/"),
            timeout_seconds=model.timeout_seconds,
            max_retries=model.max_retries,
            reasoning_effort=model.reasoning_effort,
        )
        return OpenAICompatibleProvider(openai_config)

    if provider == "anthropic":
        api_key = source.get(model.api_key_env) or source.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderConfigError(
                f"Missing API key: environment variable {model.api_key_env!r} is not set."
            )
        anthropic_config = AnthropicConfig(
            api_key=api_key,
            base_url=(model.base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/"),
            timeout_seconds=model.timeout_seconds,
            max_retries=model.max_retries,
        )
        return AnthropicProvider(anthropic_config)

    raise ProviderConfigError(f"Unknown provider: {provider!r}")
