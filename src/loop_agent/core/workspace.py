"""Workspace resolution and path-safety helpers.

The system defaults to the current working directory. An explicit override (CLI
flag) or a configured ``workspace.path`` takes precedence. Path-denylist matching
(from the safety config) prevents the agent from touching sensitive files such
as ``.env`` or anything under ``secrets/``/``auth/``/``payments/``.
"""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

from loop_agent.core.config import WorkspaceConfig


def resolve_workspace(
    config: WorkspaceConfig,
    *,
    override: str | None = None,
    cwd: Path | None = None,
) -> Path:
    """Resolve the active workspace directory (defaults to CWD)."""
    if override:
        return Path(override).expanduser().resolve()
    if config.path:
        return Path(config.path).expanduser().resolve()
    base = cwd if cwd is not None else Path.cwd()
    return base.resolve()


def relative_to_workspace(path: Path, workspace: Path) -> str | None:
    """Return the workspace-relative posix path, or ``None`` if outside it."""
    try:
        relative = path.resolve().relative_to(workspace.resolve())
    except ValueError:
        return None
    return relative.as_posix()


def is_within_workspace(path: Path, workspace: Path) -> bool:
    """Return whether ``path`` resolves to a location inside ``workspace``."""
    return relative_to_workspace(path, workspace) is not None


def denylist_match(relative_path: str, denylist: list[str]) -> str | None:
    """Return the first denylist glob that matches ``relative_path`` (or None)."""
    normalized = relative_path[2:] if relative_path.startswith("./") else relative_path
    normalized = normalized.lstrip("/")
    basename = normalized.rsplit("/", 1)[-1]
    for pattern in denylist:
        if fnmatch(normalized, pattern) or fnmatch(basename, pattern):
            return pattern
        # Support ``dir/**`` style prefixes against nested paths.
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            if normalized == prefix or normalized.startswith(prefix + "/"):
                return pattern
        if pattern.endswith("/*") and normalized.startswith(pattern[:-2] + "/"):
            return pattern
    return None
