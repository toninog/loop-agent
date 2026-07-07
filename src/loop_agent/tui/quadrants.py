"""Quadrant panel widget: title, status badge, and a scrollable message log."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Label, RichLog

from loop_agent.core.run_state import QuadrantStatus

_STATUS_STYLE: dict[QuadrantStatus, str] = {
    QuadrantStatus.IDLE: "dim",
    QuadrantStatus.RUNNING: "yellow",
    QuadrantStatus.WAITING: "cyan",
    QuadrantStatus.PASSED: "green",
    QuadrantStatus.FAILED: "red",
    QuadrantStatus.PAUSED: "magenta",
    QuadrantStatus.CANCELLED: "red",
    QuadrantStatus.ERRORED: "red",
}


class QuadrantPanel(Vertical):
    """A single quadrant: a titled, status-badged log surface."""

    def __init__(self, title: str, *, panel_id: str) -> None:
        super().__init__(id=f"panel-{panel_id}")
        self._title = title
        self._panel_id = panel_id
        self._status = QuadrantStatus.IDLE

    def compose(self) -> ComposeResult:
        yield Label(self._header_text(), id=f"title-{self._panel_id}")
        log = RichLog(id=f"log-{self._panel_id}", highlight=False, markup=True, wrap=True)
        log.can_focus = True
        yield log

    def _header_text(self) -> str:
        style = _STATUS_STYLE.get(self._status, "white")
        return f"[b]{self._title}[/b]  [{style}]{self._status.value.upper()}[/{style}]"

    @property
    def log_widget(self) -> RichLog:
        return self.query_one(f"#log-{self._panel_id}", RichLog)

    @property
    def status(self) -> QuadrantStatus:
        return self._status

    def set_status(self, status: QuadrantStatus) -> None:
        """Update the status badge in the title."""
        self._status = status
        self.query_one(f"#title-{self._panel_id}", Label).update(self._header_text())

    def write_line(self, text: str) -> None:
        """Append a line to the panel's log."""
        self.log_widget.write(text)
