"""Smoke tests: the vendored deltaflow harness imports and instantiates."""

from __future__ import annotations


def test_vendored_agent_imports() -> None:
    from loop_agent.vendor.deltaflow_agent import (
        AgentHarness,
        AgentHarnessConfig,
        AgentTool,
        SimpleCancellationToken,
        run_agent_loop,
    )

    assert AgentHarness is not None
    assert AgentHarnessConfig is not None
    assert AgentTool is not None
    assert run_agent_loop is not None
    token = SimpleCancellationToken()
    assert token.is_cancelled() is False
    token.cancel()
    assert token.is_cancelled() is True


def test_vendored_ai_imports() -> None:
    from loop_agent.vendor.deltaflow_ai import (
        AnthropicProvider,
        FakeProvider,
        ModelProvider,
        OpenAICompatibleProvider,
    )

    assert AnthropicProvider is not None
    assert OpenAICompatibleProvider is not None
    assert ModelProvider is not None
    fake = FakeProvider(streams=[])
    assert fake.calls == []


def test_vendored_harness_constructs() -> None:
    from loop_agent.vendor.deltaflow_agent import AgentHarness, AgentHarnessConfig
    from loop_agent.vendor.deltaflow_ai import FakeProvider

    harness = AgentHarness(
        AgentHarnessConfig(
            provider=FakeProvider(streams=[]),
            model="fake-model",
            system="you are a test harness",
        )
    )
    assert harness.is_running is False
    assert harness.messages == ()
