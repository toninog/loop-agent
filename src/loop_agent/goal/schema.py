"""Structured goal specification produced by the Goal Evaluator."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class GoalSpec(BaseModel):
    """A normalized, actionable goal specification.

    The evaluator turns free-text goals into this structure so the Agent never
    receives an ambiguous task and the Judge has explicit, evidence-based
    success criteria to check against.
    """

    model_config = ConfigDict(extra="ignore")

    original_goal: str = ""
    normalized_goal: str = ""
    constraints: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    evidence_required: list[str] = Field(default_factory=list)
    expected_artifacts: list[str] = Field(default_factory=list)
    validation_plan: list[str] = Field(default_factory=list)
    end_state: str = ""
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    tools_likely_needed: list[str] = Field(default_factory=list)
    requires_user_clarification: bool = False
    clarifying_questions: list[str] = Field(default_factory=list)

    def is_actionable(self) -> bool:
        """A goal is actionable when it needs no clarification and has criteria."""
        return not self.requires_user_clarification and bool(self.success_criteria)

    def summary(self) -> str:
        """A short human-readable summary for the TUI/notifications."""
        if self.requires_user_clarification:
            questions = "; ".join(self.clarifying_questions) or "(no questions provided)"
            return f"Needs clarification: {questions}"
        return self.normalized_goal or self.original_goal
