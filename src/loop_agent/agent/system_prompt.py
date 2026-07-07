"""System and iteration prompts for the Agent quadrant."""

from __future__ import annotations

from pathlib import Path

from loop_agent.goal.schema import GoalSpec

AGENT_SYSTEM_PROMPT = """\
You are the Agent in a four-quadrant autonomous engineering loop. You execute a
structured goal specification by editing files and running commands in the
workspace using the tools available to you.

Operating rules:
- Work only inside the workspace. Never touch denylisted paths (secrets, .env,
  auth/, payments/, credentials). Those tools will refuse anyway.
- Prefer small, verifiable steps. After making changes, validate them (run the
  tests / commands named in the validation plan) before declaring done.
- Produce the expected artifacts and leave evidence (test output, files) that an
  independent judge can inspect WITHOUT seeing this conversation.
- When you believe the goal is met, stop calling tools and reply with a concise
  final summary: what you changed, what you verified, and where the evidence is.
- If a judge later returns a failure report, you will receive it as a new
  message; continue from the current workspace state and fix the reported
  issues. Do not start over unless necessary.
"""


def _bullets(title: str, items: list[str]) -> str:
    if not items:
        return f"{title}: (none specified)"
    lines = "\n".join(f"  - {item}" for item in items)
    return f"{title}:\n{lines}"


def build_agent_system_prompt(
    goal_spec: GoalSpec,
    workspace: Path,
    *,
    base_prompt: str | None = None,
) -> str:
    """Compose the agent system prompt with workspace + goal context."""
    base = base_prompt or AGENT_SYSTEM_PROMPT
    return f"{base}\n\nActive workspace: {workspace}\n"


def build_agent_task_prompt(goal_spec: GoalSpec) -> str:
    """Build the first user message describing the task from the GoalSpec."""
    sections = [
        f"GOAL: {goal_spec.normalized_goal or goal_spec.original_goal}",
        f"END STATE: {goal_spec.end_state}" if goal_spec.end_state else "",
        _bullets("CONSTRAINTS", goal_spec.constraints),
        _bullets("SUCCESS CRITERIA", goal_spec.success_criteria),
        _bullets("EVIDENCE REQUIRED", goal_spec.evidence_required),
        _bullets("EXPECTED ARTIFACTS", goal_spec.expected_artifacts),
        _bullets("VALIDATION PLAN", goal_spec.validation_plan),
    ]
    return "\n\n".join(section for section in sections if section)


def build_feedback_prompt(feedback: str, iteration: int) -> str:
    """Build the follow-up message injecting a judge failure report."""
    return (
        f"The judge REJECTED the previous attempt (iteration {iteration}).\n"
        f"Address the following required fixes and re-validate:\n\n{feedback.strip()}\n\n"
        "Continue from the current workspace state."
    )
