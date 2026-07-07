"""Structured evaluation report produced by the Judge."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JudgeStatus = Literal["pass", "fail"]
Confidence = Literal["low", "medium", "high"]


class JudgeReport(BaseModel):
    """The Judge's independent verdict on an agent attempt."""

    model_config = ConfigDict(extra="ignore")

    status: JudgeStatus = "fail"
    summary: str = ""
    evidence_checked: list[str] = Field(default_factory=list)
    tests_run: list[str] = Field(default_factory=list)
    screenshots_reviewed: list[str] = Field(default_factory=list)
    constraints_checked: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    required_fixes: list[str] = Field(default_factory=list)
    confidence: Confidence = "low"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def feedback(self) -> str:
        """Render a failure report for injection back into the agent."""
        parts: list[str] = []
        if self.summary:
            parts.append(f"Summary: {self.summary}")
        if self.failures:
            parts.append("Failures:\n" + "\n".join(f"- {f}" for f in self.failures))
        if self.required_fixes:
            parts.append("Required fixes:\n" + "\n".join(f"- {f}" for f in self.required_fixes))
        return "\n\n".join(parts) or "The judge rejected the attempt without specifics."
