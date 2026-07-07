"""Tests for the Textual TUI app (via Pilot)."""

from __future__ import annotations

import json
from pathlib import Path

from loop_agent.core.config import AppConfig, ToolPermissions
from loop_agent.core.events import Quadrant, RunEvent, Stage
from loop_agent.core.run_state import QuadrantStatus, RunPhase
from loop_agent.tui.app import LoopAgentApp
from loop_agent.tui.help import HelpScreen, build_help_text
from loop_agent.tui.keybindings import KEYBINDINGS
from loop_agent.tui.quadrants import QuadrantPanel
from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

SPEC_JSON = {
    "original_goal": "greeting",
    "normalized_goal": "Create greeting.txt with hello",
    "success_criteria": ["greeting.txt exists"],
    "expected_artifacts": ["greeting.txt"],
    "requires_user_clarification": False,
}
PASS_REPORT = {"status": "pass", "summary": "ok", "confidence": "high"}


def _stream(content: str) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(message=AssistantMessage(content=content)),
    ]


def _app(tmp_path: Path) -> LoopAgentApp:
    config = AppConfig()
    config.runs_dir = str(tmp_path / ".runs")
    config.agent.tools = ToolPermissions(file_edit=True, shell=False)
    config.judge.tools = ToolPermissions(pytest=False, file_edit=False, shell=False)
    providers = {
        "goal_evaluator": FakeProvider(streams=[_stream(json.dumps(SPEC_JSON))]),
        "agent": FakeProvider(streams=[_stream("done, greeting.txt created")]),
        "judge": FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))]),
    }
    return LoopAgentApp(
        config=config,
        workspace=tmp_path / "ws",
        providers=providers,
        auto_approve=True,
    )


def test_keybindings_cover_required_actions() -> None:
    actions = {b.action for b in KEYBINDINGS}
    required = {
        "cycle_focus",
        "submit_goal",
        "pause_run",
        "resume_run",
        "cancel_run",
        "restart_run",
        "approve_goal",
        "reject_goal",
        "manual_judge",
        "toggle_logs",
        "help",
        "quit",
    }
    assert required <= actions
    assert "Keyboard shortcuts" in build_help_text()


async def test_app_composes_four_quadrants(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        panels = pilot.app.query(QuadrantPanel)
        assert len(panels) == 4
        ids = {p.id for p in panels}
        assert ids == {
            "panel-goal",
            "panel-goal_evaluator",
            "panel-agent",
            "panel-judge",
        }
        assert pilot.app.query_one("#status-bar")
        assert pilot.app.query_one("#goal-input")


async def test_focus_cycle_action(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await pilot.press("f6")
        await pilot.pause()
        focused = pilot.app.focused
        assert focused is not None
        assert focused.id in {
            "log-goal",
            "log-goal_evaluator",
            "log-agent",
            "log-judge",
            "goal-input",
        }


async def test_event_updates_quadrant_status(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await pilot.app._on_event(
            RunEvent(stage=Stage.JUDGE_PASSED, quadrant=Quadrant.JUDGE, message="verified")
        )
        await pilot.pause()
        judge_panel = pilot.app.query_one("#panel-judge", QuadrantPanel)
        assert judge_panel.status == QuadrantStatus.PASSED


async def test_help_screen_opens_and_closes(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await pilot.press("f1")
        await pilot.pause()
        assert isinstance(pilot.app.screen, HelpScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, HelpScreen)


async def test_end_to_end_run_updates_quadrants(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await pilot.app.run_goal("make a greeting file")
        await pilot.pause()
        assert pilot.app._orch is not None
        assert pilot.app._orch.state.phase == RunPhase.PASSED
        assert pilot.app.query_one("#panel-judge", QuadrantPanel).status == QuadrantStatus.PASSED
        assert pilot.app.query_one("#panel-agent", QuadrantPanel).status in (
            QuadrantStatus.PASSED,
            QuadrantStatus.WAITING,
        )


async def test_input_switches_to_agent_mode_on_agent_start(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        # AGENT_STARTED should flip the chat bar to agent mode.
        await pilot.app._on_event(
            RunEvent(stage=Stage.AGENT_STARTED, quadrant=Quadrant.AGENT, message="go", iteration=1)
        )
        await pilot.pause()
        assert pilot.app._input_mode == "agent"
        placeholder = pilot.app.query_one("#goal-input").placeholder
        assert "agent" in placeholder.lower()

        # A final event switches the chat bar to continue mode (follow-up tasks).
        await pilot.app._on_event(
            RunEvent(stage=Stage.FINAL_SUCCESS, quadrant=Quadrant.SYSTEM, message="done")
        )
        await pilot.pause()
        assert pilot.app._input_mode == "continue"


async def test_agent_mode_input_routes_to_agent(tmp_path: Path) -> None:
    from textual.widgets import Input

    (tmp_path / "ws").mkdir()
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        captured: list[str] = []

        class _StubOrch:
            def queue_agent_message(self, text: str) -> bool:
                captured.append(text)
                return True

        pilot.app._orch = _StubOrch()  # type: ignore[assignment]
        pilot.app._input_mode = "agent"
        input_widget = pilot.app.query_one("#goal-input", Input)
        pilot.app.on_input_submitted(Input.Submitted(input_widget, "status please"))
        await pilot.pause()
        assert captured == ["status please"]
