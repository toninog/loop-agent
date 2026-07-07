"""Tests for heavier tools (playwright, browser-use, screenshots) degradation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from loop_agent.core.config import SafetyConfig, ToolPermissions
from loop_agent.core.persistence import read_jsonl
from loop_agent.tools.browser_use import make_browser_tool, run_browser_task
from loop_agent.tools.playwright_runner import make_playwright_tool, run_playwright
from loop_agent.tools.registry import ToolContext, build_agent_tools
from loop_agent.tools.screenshots import (
    ScreenshotResult,
    capture_screenshot,
    make_screenshot_eval_tool,
    make_screenshot_tool,
)

_PLAYWRIGHT = importlib.util.find_spec("playwright") is not None
_BROWSER_USE = importlib.util.find_spec("browser_use") is not None


def _context(
    tmp_path: Path, tools: ToolPermissions, safety: SafetyConfig | None = None
) -> ToolContext:
    outputs = tmp_path / "command_outputs"
    outputs.mkdir(exist_ok=True)
    return ToolContext(
        workspace=tmp_path,
        tools=tools,
        safety=safety or SafetyConfig(),
        audit_path=tmp_path / "tool_calls.jsonl",
        command_outputs_dir=outputs,
        screenshots_dir=tmp_path / "screenshots",
    )


async def test_screenshot_skips_when_playwright_absent(tmp_path: Path) -> None:
    if _PLAYWRIGHT:
        return  # environment has playwright; degradation path not exercised
    tool = make_screenshot_tool(_context(tmp_path, ToolPermissions(playwright=True)))
    result = await tool.execute({"target": "https://example.com"})
    # allow_network False by default -> blocked before even reaching playwright.
    assert result.ok is False


async def test_screenshot_local_target_degrades_gracefully(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    html = workspace / "page.html"
    html.write_text("<html><body><h1>hi</h1></body></html>")
    context = _context(workspace, ToolPermissions(playwright=True))
    tool = make_screenshot_tool(context)
    result = await tool.execute({"target": str(html), "name": "shot.png"})
    if _PLAYWRIGHT:
        assert result.ok is True
        assert (workspace / "screenshots" / "shot.png").is_file()
    else:
        assert result.ok is False
        assert "playwright not installed" in (result.error or "")
    # Either way it was audited.
    assert read_jsonl(context.audit_path)


async def test_screenshot_disabled_by_permission(tmp_path: Path) -> None:
    tool = make_screenshot_tool(_context(tmp_path, ToolPermissions(playwright=False)))
    result = await tool.execute({"target": "page.html"})
    assert result.ok is False
    assert "disabled" in (result.error or "")


async def test_screenshot_network_blocked(tmp_path: Path) -> None:
    context = _context(
        tmp_path, ToolPermissions(playwright=True), SafetyConfig(allow_network=False)
    )
    tool = make_screenshot_tool(context)
    result = await tool.execute({"target": "https://example.com"})
    assert result.ok is False
    assert "network" in (result.error or "")


async def test_screenshot_eval_reports_missing_and_present(tmp_path: Path) -> None:
    context = _context(tmp_path, ToolPermissions(screenshot_eval=True))
    tool = make_screenshot_eval_tool(context)
    missing = await tool.execute({"path": str(tmp_path / "nope.png")})
    assert missing.ok is False
    img = tmp_path / "real.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n fake bytes")
    present = await tool.execute({"path": str(img)})
    assert present.ok is True
    assert "exists" in present.content


async def test_playwright_runner_degrades(tmp_path: Path) -> None:
    result = await run_playwright("about:blank")
    if _PLAYWRIGHT:
        assert result.ran is True
    else:
        assert result.ran is False
        assert result.skipped_reason == "playwright not installed"


async def test_playwright_tool_network_gate(tmp_path: Path) -> None:
    context = _context(
        tmp_path, ToolPermissions(playwright=True), SafetyConfig(allow_network=False)
    )
    tool = make_playwright_tool(context)
    result = await tool.execute({"target": "https://example.com"})
    assert result.ok is False
    assert "network" in (result.error or "")


async def test_browser_tool_degrades(tmp_path: Path) -> None:
    context = _context(
        tmp_path, ToolPermissions(browser=True), SafetyConfig(allow_network=True)
    )
    tool = make_browser_tool(context)
    result = await tool.execute({"task": "open example.com"})
    assert result.ok is False  # not configured / not installed
    assert result.error is not None
    outcome = await run_browser_task("noop")
    assert outcome.ran is False


async def test_browser_tool_gated_by_network(tmp_path: Path) -> None:
    context = _context(tmp_path, ToolPermissions(browser=True), SafetyConfig(allow_network=False))
    tool = make_browser_tool(context)
    result = await tool.execute({"task": "open example.com"})
    assert result.ok is False
    assert "safety" in (result.error or "") or "disabled" in (result.error or "")


def test_registry_includes_heavy_tools_when_enabled(tmp_path: Path) -> None:
    context = _context(
        tmp_path,
        ToolPermissions(
            file_edit=True, playwright=True, browser=True, screenshot_eval=True
        ),
        SafetyConfig(allow_network=True),
    )
    names = build_agent_tools(context).names()
    assert "playwright" in names
    assert "screenshot" in names
    assert "screenshot_eval" in names
    assert "browser" in names


def test_registry_omits_heavy_tools_when_disabled(tmp_path: Path) -> None:
    names = build_agent_tools(_context(tmp_path, ToolPermissions(file_edit=True))).names()
    for name in ("playwright", "screenshot", "screenshot_eval", "browser"):
        assert name not in names


def test_screenshot_result_dataclass() -> None:
    result = ScreenshotResult(captured=False, skipped_reason="x")
    assert result.captured is False
    _ = capture_screenshot  # referenced for import coverage
