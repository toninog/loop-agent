"""Tests for the Goal schema, JSON extraction, and the Goal Evaluator."""

from __future__ import annotations

import json

from loop_agent.core.config import GoalEvaluatorConfig, LoopLimits
from loop_agent.core.jsonio import extract_json_object
from loop_agent.goal.evaluator import GoalEvaluator
from loop_agent.goal.schema import GoalSpec
from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

VALID_SPEC = {
    "original_goal": "add a hello endpoint",
    "normalized_goal": "Add GET /hello returning 'hello' to the Flask app",
    "constraints": ["do not modify auth"],
    "success_criteria": ["GET /hello returns 200 with body 'hello'"],
    "evidence_required": ["pytest output"],
    "expected_artifacts": ["app.py", "test_hello.py"],
    "validation_plan": ["run pytest -k hello"],
    "end_state": "endpoint exists and tests pass",
    "assumptions": ["Flask app exists"],
    "risks": ["route collision"],
    "tools_likely_needed": ["file_edit", "pytest"],
    "requires_user_clarification": False,
    "clarifying_questions": [],
}


def _stream(content: str) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(message=AssistantMessage(content=content)),
    ]


def _config(retries: int = 2) -> GoalEvaluatorConfig:
    return GoalEvaluatorConfig(limits=LoopLimits(max_evaluator_retries=retries))


def test_extract_json_object_handles_fences_and_prose() -> None:
    text = "Sure!\n```json\n{\"a\": 1, \"b\": [2, 3]}\n```\nDone."
    assert extract_json_object(text) == {"a": 1, "b": [2, 3]}
    assert extract_json_object("no json here") is None
    assert extract_json_object('{"nested": {"x": "}"}}') == {"nested": {"x": "}"}}


def test_goal_spec_actionability() -> None:
    spec = GoalSpec.model_validate(VALID_SPEC)
    assert spec.is_actionable() is True
    unclear = GoalSpec(requires_user_clarification=True, clarifying_questions=["what stack?"])
    assert unclear.is_actionable() is False
    assert "what stack?" in unclear.summary()


async def test_evaluator_parses_valid_spec() -> None:
    provider = FakeProvider(streams=[_stream(json.dumps(VALID_SPEC))])
    evaluator = GoalEvaluator(provider, config=_config())
    result = await evaluator.evaluate("add a hello endpoint")
    assert result.attempts == 1
    assert result.error is None
    assert result.spec.is_actionable() is True
    assert result.spec.success_criteria == ["GET /hello returns 200 with body 'hello'"]


async def test_evaluator_retries_on_malformed_then_succeeds() -> None:
    provider = FakeProvider(
        streams=[
            _stream("this is not json at all"),
            _stream(json.dumps(VALID_SPEC)),
        ]
    )
    evaluator = GoalEvaluator(provider, config=_config(retries=2))
    result = await evaluator.evaluate("add a hello endpoint")
    assert result.attempts == 2
    assert result.error is None
    assert result.spec.normalized_goal.startswith("Add GET /hello")
    assert result.parse_errors  # first attempt recorded a parse error


async def test_evaluator_detects_clarification_request() -> None:
    clarify = dict(VALID_SPEC)
    clarify["requires_user_clarification"] = True
    clarify["clarifying_questions"] = ["Which web framework should I use?"]
    provider = FakeProvider(streams=[_stream(json.dumps(clarify))])
    evaluator = GoalEvaluator(provider, config=_config())
    result = await evaluator.evaluate("make it faster")
    assert result.spec.requires_user_clarification is True
    assert result.spec.is_actionable() is False
    assert "Which web framework" in result.spec.clarifying_questions[0]


async def test_evaluator_degrades_to_clarification_when_all_malformed() -> None:
    provider = FakeProvider(streams=[_stream("garbage"), _stream("still garbage")])
    evaluator = GoalEvaluator(provider, config=_config(retries=1))  # 2 attempts
    result = await evaluator.evaluate("do something vague")
    assert result.attempts == 2
    assert result.error is not None
    assert result.spec.requires_user_clarification is True
    assert result.spec.original_goal == "do something vague"


async def test_evaluator_handles_provider_error() -> None:
    from loop_agent.vendor.deltaflow_ai.events import ProviderErrorEvent

    provider = FakeProvider(
        streams=[
            [ProviderErrorEvent(message="boom")],
            _stream(json.dumps(VALID_SPEC)),
        ]
    )
    evaluator = GoalEvaluator(provider, config=_config(retries=2))
    result = await evaluator.evaluate("add a hello endpoint")
    assert result.error is None
    assert result.spec.is_actionable() is True
    assert any("provider error" in e for e in result.parse_errors)
