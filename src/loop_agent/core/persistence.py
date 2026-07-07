"""On-disk run persistence and the ``.runs/<run-id>/`` audit layout.

Layout (per run):

    .runs/<run-id>/
      goal.txt
      goal_spec.json
      evaluator_output.json
      state.json
      events.jsonl
      final_report.md
      agent/iterations/NNN/{prompt.json,output.md,tool_calls.jsonl,command_outputs/,diffs.patch}
      judge/evaluations/NNN/{judge_report.json,tool_calls.jsonl,screenshots/,test_results/}
      telegram/notifications.jsonl

All writers are resilient: directories are created on demand and reads of
missing files return empty results rather than raising.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_hex
from typing import Any

from loop_agent.core.events import RunEvent
from loop_agent.core.run_state import RunState


def new_run_id() -> str:
    """Generate a sortable, unique run id (UTC timestamp + short random)."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{token_hex(3)}"


@dataclass(frozen=True, slots=True)
class RunPaths:
    """Resolved filesystem paths for a single run."""

    root: Path

    @property
    def goal_txt(self) -> Path:
        return self.root / "goal.txt"

    @property
    def goal_spec_json(self) -> Path:
        return self.root / "goal_spec.json"

    @property
    def evaluator_output_json(self) -> Path:
        return self.root / "evaluator_output.json"

    @property
    def state_json(self) -> Path:
        return self.root / "state.json"

    @property
    def events_jsonl(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def final_report_md(self) -> Path:
        return self.root / "final_report.md"

    @property
    def telegram_dir(self) -> Path:
        return self.root / "telegram"

    @property
    def notifications_jsonl(self) -> Path:
        return self.telegram_dir / "notifications.jsonl"

    @property
    def agent_iterations_dir(self) -> Path:
        return self.root / "agent" / "iterations"

    @property
    def judge_evaluations_dir(self) -> Path:
        return self.root / "judge" / "evaluations"

    def agent_iteration_dir(self, iteration: int) -> Path:
        return self.agent_iterations_dir / f"{iteration:03d}"

    def judge_evaluation_dir(self, evaluation: int) -> Path:
        return self.judge_evaluations_dir / f"{evaluation:03d}"

    @property
    def run_id(self) -> str:
        return self.root.name


def create_run(runs_dir: str | Path, run_id: str | None = None) -> RunPaths:
    """Create a fresh run directory and its subdirectories."""
    resolved_id = run_id or new_run_id()
    root = Path(runs_dir) / resolved_id
    paths = RunPaths(root=root)
    root.mkdir(parents=True, exist_ok=True)
    paths.telegram_dir.mkdir(parents=True, exist_ok=True)
    paths.agent_iterations_dir.mkdir(parents=True, exist_ok=True)
    paths.judge_evaluations_dir.mkdir(parents=True, exist_ok=True)
    return paths


def open_run(runs_dir: str | Path, run_id: str) -> RunPaths:
    """Return :class:`RunPaths` for an existing run (for resume/inspection)."""
    return RunPaths(root=Path(runs_dir) / run_id)


def list_runs(runs_dir: str | Path) -> list[str]:
    """Return sorted run ids present under ``runs_dir`` (newest last)."""
    base = Path(runs_dir)
    if not base.is_dir():
        return []
    return sorted(child.name for child in base.iterdir() if child.is_dir())


def ensure_iteration_dir(paths: RunPaths, iteration: int) -> Path:
    """Create and return an agent iteration directory."""
    directory = paths.agent_iteration_dir(iteration)
    (directory / "command_outputs").mkdir(parents=True, exist_ok=True)
    return directory


def ensure_evaluation_dir(paths: RunPaths, evaluation: int) -> Path:
    """Create and return a judge evaluation directory."""
    directory = paths.judge_evaluation_dir(evaluation)
    (directory / "screenshots").mkdir(parents=True, exist_ok=True)
    (directory / "test_results").mkdir(parents=True, exist_ok=True)
    return directory


def append_jsonl(path: str | Path, obj: Any) -> None:
    """Append a single JSON object as a line to ``path`` (creating dirs)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all JSON objects from a jsonl file; missing file -> empty list."""
    target = Path(path)
    if not target.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def write_json(path: str | Path, obj: Any) -> None:
    """Write a pretty-printed JSON document (creating parent dirs)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        target.write_text(obj, encoding="utf-8")
        return
    target.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    """Write text content (creating parent dirs)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def append_event(paths: RunPaths, event: RunEvent) -> None:
    """Append an orchestration event to ``events.jsonl``."""
    append_jsonl(paths.events_jsonl, event.model_dump(mode="json"))


def read_events(paths: RunPaths) -> list[RunEvent]:
    """Read all persisted events for a run."""
    return [RunEvent.model_validate(record) for record in read_jsonl(paths.events_jsonl)]


def save_state(paths: RunPaths, state: RunState) -> None:
    """Persist run state to ``state.json``."""
    state.touch()
    write_json(paths.state_json, state.model_dump(mode="json"))


def load_state(paths: RunPaths) -> RunState | None:
    """Load run state from ``state.json``; ``None`` if absent/corrupt."""
    if not paths.state_json.is_file():
        return None
    try:
        raw = json.loads(paths.state_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return RunState.model_validate(raw)
