"""Project directory management.

A "project" is a named subdirectory under the configured ``projects_dir``. Each
project becomes the workspace for a run. Projects can be created, listed, and
switched from the TUI or Telegram.

Layout:
    <projects_dir>/
      my-web-scraper/       <- project workspace
      video-downloader/     <- another project workspace
      ...

The active project is persisted in ``.runs/active_project`` so restarts
automatically resume in the same project.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ProjectInfo:
    """Summary of a project directory."""

    name: str
    path: Path
    exists: bool
    file_count: int = 0


def _slugify(name: str) -> str:
    """Convert a project name to a safe directory name."""
    slug = re.sub(r"[^\w\s-]", "", name.lower())
    slug = re.sub(r"[\s_]+", "-", slug).strip("-")
    return slug or "project"


def resolve_projects_dir(config_value: str | None, cwd: Path | None = None) -> Path | None:
    """Resolve the projects directory from config (None if not configured)."""
    if not config_value:
        return None
    path = Path(config_value).expanduser()
    if not path.is_absolute():
        base = cwd if cwd is not None else Path.cwd()
        path = base / path
    return path.resolve()


def create_project(projects_dir: Path, name: str) -> ProjectInfo:
    """Create a new project directory and return its info."""
    slug = _slugify(name)
    project_path = projects_dir / slug
    project_path.mkdir(parents=True, exist_ok=True)
    return ProjectInfo(name=slug, path=project_path, exists=True)


def list_projects(projects_dir: Path) -> list[ProjectInfo]:
    """List all project directories under the projects root."""
    if not projects_dir.is_dir():
        return []
    projects: list[ProjectInfo] = []
    for child in sorted(projects_dir.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            # Shallow file count (top-level only) to avoid scanning huge trees.
            try:
                file_count = sum(1 for f in child.iterdir() if f.is_file())
            except PermissionError:
                file_count = 0
            projects.append(
                ProjectInfo(
                    name=child.name,
                    path=child,
                    exists=True,
                    file_count=file_count,
                )
            )
    return projects


def get_project(projects_dir: Path, name: str) -> ProjectInfo | None:
    """Get info for an existing project (by name or slug), or None."""
    slug = _slugify(name)
    project_path = projects_dir / slug
    if project_path.is_dir():
        file_count = sum(1 for f in project_path.iterdir() if f.is_file())
        return ProjectInfo(name=slug, path=project_path, exists=True, file_count=file_count)
    # Try exact name match too.
    exact = projects_dir / name
    if exact.is_dir():
        file_count = sum(1 for f in exact.iterdir() if f.is_file())
        return ProjectInfo(name=name, path=exact, exists=True, file_count=file_count)
    return None


def save_active_project(runs_dir: str | Path, project_name: str) -> None:
    """Persist the active project name so restarts resume in the same project."""
    active_file = Path(runs_dir) / "active_project"
    active_file.parent.mkdir(parents=True, exist_ok=True)
    active_file.write_text(project_name, encoding="utf-8")


def load_active_project(runs_dir: str | Path) -> str | None:
    """Load the previously active project name, or None."""
    active_file = Path(runs_dir) / "active_project"
    if not active_file.is_file():
        return None
    name = active_file.read_text(encoding="utf-8").strip()
    return name or None
