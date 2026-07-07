"""Central keybinding table, shared by the TUI app and the help/README.

Each entry is (key, action, description). The app builds its Textual bindings
from this list so the help screen and documentation never drift from reality.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class KeyBinding:
    """A single keybinding definition."""

    key: str
    action: str
    description: str
    show: bool = True


KEYBINDINGS: tuple[KeyBinding, ...] = (
    KeyBinding("f6", "cycle_focus", "Cycle focus through quadrants"),
    KeyBinding("ctrl+s", "submit_goal", "Submit goal"),
    KeyBinding("ctrl+p", "pause_run", "Pause run"),
    KeyBinding("ctrl+r", "resume_run", "Resume run"),
    KeyBinding("ctrl+x", "cancel_run", "Cancel run"),
    KeyBinding("ctrl+n", "restart_run", "Restart run"),
    KeyBinding("ctrl+a", "approve_goal", "Approve goal evaluation"),
    KeyBinding("ctrl+j", "reject_goal", "Reject goal evaluation"),
    KeyBinding("ctrl+g", "manual_judge", "Trigger manual judge run"),
    KeyBinding("ctrl+l", "toggle_logs", "Toggle logs / details"),
    KeyBinding("f1", "help", "Show help"),
    KeyBinding("ctrl+q", "quit", "Quit"),
)


def bindings_as_tuples() -> list[tuple[str, str, str]]:
    """Return bindings as (key, action, description) tuples for Textual."""
    return [(b.key, b.action, b.description) for b in KEYBINDINGS]
