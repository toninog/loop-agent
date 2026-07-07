"""Goal Evaluator: free-text goal -> validated :class:`GoalSpec`.

The evaluator drives one or more LLM completions, parses the JSON result,
validates it against :class:`GoalSpec`, and retries (up to
``max_evaluator_retries``) with repair feedback when the output is malformed.
If every attempt fails it degrades to a clarification-requesting spec rather
than crashing the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loop_agent.core.completion import complete_text
from loop_agent.core.config import GoalEvaluatorConfig
from loop_agent.core.events import EventBus, Quadrant, emit_llm_interaction
from loop_agent.core.jsonio import extract_json_object
from loop_agent.goal.schema import GoalSpec
from loop_agent.goal.system_prompt import (
    GOAL_EVALUATOR_SYSTEM_PROMPT,
    build_evaluator_user_prompt,
)
from loop_agent.vendor.deltaflow_ai.provider import CancellationToken, ModelProvider


@dataclass(slots=True)
class GoalEvaluationResult:
    """Outcome of an evaluation attempt sequence."""

    spec: GoalSpec
    raw_output: str = ""
    attempts: int = 0
    error: str | None = None
    parse_errors: list[str] = field(default_factory=list)


class GoalEvaluator:
    """Turns free-text goals into structured, validated goal specs."""

    def __init__(
        self,
        provider: ModelProvider,
        *,
        config: GoalEvaluatorConfig,
        system_prompt: str | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self._provider = provider
        self._config = config
        self._system = system_prompt or config.system_prompt or GOAL_EVALUATOR_SYSTEM_PROMPT
        self._bus = bus

    async def evaluate(
        self,
        goal_text: str,
        *,
        feedback: str | None = None,
        signal: CancellationToken | None = None,
    ) -> GoalEvaluationResult:
        """Evaluate ``goal_text`` into a :class:`GoalSpec`."""
        max_attempts = max(1, self._config.limits.max_evaluator_retries + 1)
        parse_errors: list[str] = []
        last_raw = ""
        repair_feedback = feedback

        for attempt in range(1, max_attempts + 1):
            user = build_evaluator_user_prompt(goal_text, repair_feedback)
            completion = await complete_text(
                self._provider,
                model=self._config.model.name,
                system=self._system,
                user=user,
                signal=signal,
            )
            last_raw = completion.text
            await emit_llm_interaction(
                self._bus,
                Quadrant.GOAL_EVALUATOR,
                request=user,
                response=completion.text or (completion.error or "(no output)"),
                label=f"evaluator attempt {attempt}",
            )
            if completion.error is not None:
                parse_errors.append(f"attempt {attempt}: provider error: {completion.error}")
                repair_feedback = "The provider errored; return only the JSON object."
                continue

            spec = self._parse(completion.text, goal_text)
            if spec is not None:
                return GoalEvaluationResult(
                    spec=spec,
                    raw_output=last_raw,
                    attempts=attempt,
                    parse_errors=parse_errors,
                )
            parse_errors.append(f"attempt {attempt}: could not parse a valid GoalSpec")
            repair_feedback = (
                "Your previous output was not a single valid JSON object matching "
                "the required schema. Return ONLY that JSON object."
            )

        # Graceful degradation: ask the user to clarify rather than crash.
        fallback = GoalSpec(
            original_goal=goal_text,
            normalized_goal="",
            requires_user_clarification=True,
            clarifying_questions=[
                "The goal could not be automatically structured. "
                "Could you restate it with concrete, verifiable success criteria?"
            ],
        )
        return GoalEvaluationResult(
            spec=fallback,
            raw_output=last_raw,
            attempts=max_attempts,
            error="evaluator failed to produce a valid GoalSpec",
            parse_errors=parse_errors,
        )

    def _parse(self, text: str, goal_text: str) -> GoalSpec | None:
        payload = extract_json_object(text)
        if payload is None:
            return None
        try:
            spec = GoalSpec.model_validate(payload)
        except ValueError:
            return None
        if not spec.original_goal:
            spec.original_goal = goal_text
        return spec
