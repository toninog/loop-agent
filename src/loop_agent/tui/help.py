"""Help text and modal help screen for the TUI."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from loop_agent.tui.keybindings import KEYBINDINGS

QUADRANT_HELP = """\
Quadrants
  Top-left     Goal            enter/edit the free-text goal; shows normalized goal
  Top-right    Goal Evaluator  turns the goal into a structured, verifiable spec
  Bottom-left  Agent           executes the goal in the workspace (retry loop)
  Bottom-right Judge           independently verifies the result from evidence only

Loop
  goal -> evaluate -> approve -> agent -> judge -> pass? done : retry with feedback
  Retries continue until the judge passes or a configured limit is reached.
"""


def build_help_text() -> str:
    """Assemble the full help text from the keybinding table."""
    lines = ["Keyboard shortcuts", ""]
    width = max(len(b.key) for b in KEYBINDINGS)
    for binding in KEYBINDINGS:
        lines.append(f"  {binding.key.ljust(width)}   {binding.description}")
    lines.append("")
    lines.append(QUADRANT_HELP)
    lines.append("Press escape or f1 to close this help.")
    return "\n".join(lines)


class HelpScreen(ModalScreen[None]):
    """A modal overlay showing keybindings and quadrant behaviour."""

    BINDINGS = [("escape", "dismiss", "Close"), ("f1", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="help-body"):
            yield Static(build_help_text(), id="help-text")

    def action_dismiss(self) -> None:  # type: ignore[override]
        self.dismiss(None)
