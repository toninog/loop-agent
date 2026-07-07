"""Resume support: inspect prior runs and reload state to continue them.

A run is "resumable" when it exists on disk and did not finish successfully.
Resuming reopens the same ``.runs/<id>/`` directory (so the audit trail
continues) and restarts the loop from the original goal. The agent's in-memory
conversation is not restored -- a fresh agent continues from the current
workspace state -- but iteration numbering continues past existing iterations so
earlier evidence is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loop_agent.core.persistence import RunPaths, list_runs, load_state, open_run
from loop_agent.core.run_state import RunState

_TERMINAL_PHASES = {"passed", "failed", "cancelled", "errored"}


@dataclass(frozen=True, slots=True)
class RunSummary:
    """A short summary of a run for listing."""

    run_id: str
    phase: str
    final_status: str | None
    goal: str
    resumable: bool


@dataclass(frozen=True, slots=True)
class ResumeInfo:
    """Everything needed to resume a run."""

    paths: RunPaths
    state: RunState
    goal_text: str
    next_iteration: int


def _next_iteration(paths: RunPaths) -> int:
    directory = paths.agent_iterations_dir
    if not directory.is_dir():
        return 0
    numbers = [int(child.name) for child in directory.iterdir() if child.name.isdigit()]
    return max(numbers) if numbers else 0


def list_run_summaries(runs_dir: str | Path) -> list[RunSummary]:
    """Return summaries for all runs under ``runs_dir`` (oldest first)."""
    summaries: list[RunSummary] = []
    for run_id in list_runs(runs_dir):
        paths = open_run(runs_dir, run_id)
        state = load_state(paths)
        goal = paths.goal_txt.read_text(encoding="utf-8") if paths.goal_txt.is_file() else ""
        phase = state.phase.value if state else "unknown"
        final_status = state.final_status if state else None
        resumable = phase not in _TERMINAL_PHASES
        summaries.append(
            RunSummary(
                run_id=run_id,
                phase=phase,
                final_status=final_status,
                goal=goal.strip(),
                resumable=resumable,
            )
        )
    return summaries


def load_resume(runs_dir: str | Path, run_id: str) -> ResumeInfo | None:
    """Load resume info for ``run_id``; ``None`` if it does not exist."""
    paths = open_run(runs_dir, run_id)
    if not paths.root.is_dir():
        return None
    state = load_state(paths)
    goal_text = paths.goal_txt.read_text(encoding="utf-8") if paths.goal_txt.is_file() else ""
    if state is None:
        state = RunState(run_id=run_id, workspace="", original_goal=goal_text)
    return ResumeInfo(
        paths=paths,
        state=state,
        goal_text=goal_text or state.original_goal,
        next_iteration=_next_iteration(paths),
    )
