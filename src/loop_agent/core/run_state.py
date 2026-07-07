"""Run state: phases, per-quadrant status, and the serializable RunState."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RunPhase(StrEnum):
    """Overall phase of a run (drives the orchestrator state machine)."""

    IDLE = "idle"
    EVALUATING = "evaluating"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    AWAITING_APPROVAL = "awaiting_approval"
    AGENT_RUNNING = "agent_running"
    JUDGING = "judging"
    PASSED = "passed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    ERRORED = "errored"


class QuadrantStatus(StrEnum):
    """Per-quadrant status surfaced in the TUI."""

    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    PASSED = "passed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    ERRORED = "errored"


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


class RunState(BaseModel):
    """Durable state for a run. Serialized to ``state.json`` for resume."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    workspace: str
    created_at: str = Field(default_factory=_utcnow_iso)
    updated_at: str = Field(default_factory=_utcnow_iso)

    phase: RunPhase = RunPhase.IDLE
    original_goal: str = ""
    goal_spec: dict[str, Any] | None = None

    iteration: int = 0
    judge_evaluation: int = 0
    consecutive_failures: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0

    approved: bool = False
    final_status: str | None = None
    final_summary: str | None = None

    quadrant_status: dict[str, QuadrantStatus] = Field(
        default_factory=lambda: {
            "goal": QuadrantStatus.IDLE,
            "goal_evaluator": QuadrantStatus.IDLE,
            "agent": QuadrantStatus.IDLE,
            "judge": QuadrantStatus.IDLE,
        }
    )

    def touch(self) -> None:
        """Update the ``updated_at`` timestamp."""
        self.updated_at = _utcnow_iso()

    def set_quadrant(self, quadrant: str, status: QuadrantStatus) -> None:
        """Set a quadrant's status and refresh the timestamp."""
        self.quadrant_status[quadrant] = status
        self.touch()
