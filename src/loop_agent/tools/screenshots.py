"""Screenshot capture and evaluation tools with graceful degradation.

These rely on optional dependencies (Playwright for capture, Pillow for basic
inspection). When a dependency is missing the tool records a skip reason and
returns a non-fatal result rather than raising, so a run never crashes because
an optional capability is unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from loop_agent.core.persistence import append_jsonl
from loop_agent.logging.audit import ToolCallRecord
from loop_agent.tools.registry import ToolContext
from loop_agent.vendor.deltaflow_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
)
from loop_agent.vendor.deltaflow_agent.types import JSONValue

_URL_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "description": "http(s) URL or workspace file path."},
        "name": {"type": "string", "description": "Optional screenshot file name."},
    },
    "required": ["target"],
}

_EVAL_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Path to a screenshot to inspect."},
    },
    "required": ["path"],
}


@dataclass(frozen=True, slots=True)
class ScreenshotResult:
    """Result of a screenshot capture attempt."""

    captured: bool
    path: str | None = None
    skipped_reason: str | None = None
    error: str | None = None


def _screenshots_dir(context: ToolContext) -> Path:
    directory = context.screenshots_dir or (context.command_outputs_dir.parent / "screenshots")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


async def capture_screenshot(
    target: str,
    output_path: Path,
    *,
    timeout_seconds: float = 30.0,
    full_page: bool = True,
) -> ScreenshotResult:
    """Capture a screenshot of ``target`` using Playwright, if available."""
    try:
        from playwright.async_api import async_playwright  # noqa: PLC0415
    except ImportError:
        return ScreenshotResult(captured=False, skipped_reason="playwright not installed")

    url = target if "://" in target else Path(target).resolve().as_uri()
    try:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page()
            await page.goto(url, timeout=timeout_seconds * 1000)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(output_path), full_page=full_page)
            await browser.close()
    except Exception as exc:  # noqa: BLE001 - browser automation isolation boundary
        return ScreenshotResult(captured=False, error=f"{type(exc).__name__}: {exc}")
    return ScreenshotResult(captured=True, path=str(output_path))


def _inspect_image(path: Path) -> tuple[bool, str]:
    """Return (exists, description) for a screenshot, using Pillow if present."""
    if not path.is_file():
        return False, "file does not exist"
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        size = path.stat().st_size
        return True, (
            f"exists ({size} bytes); Pillow not installed so dimensions and visual "
            "analysis are unavailable"
        )
    try:
        with Image.open(path) as image:
            width, height = image.size
        return True, f"exists, {width}x{height}px"
    except Exception as exc:  # noqa: BLE001
        return True, f"exists but could not be read: {exc}"


def _audit(context: ToolContext, tool: str, arguments: Mapping[str, JSONValue],
           result: AgentToolResult) -> None:
    record = ToolCallRecord(
        tool=tool,
        arguments=dict(arguments),
        ok=result.ok,
        content=result.content[: context.max_output_chars],
        error=result.error,
    )
    append_jsonl(context.audit_path, record.model_dump(mode="json"))


def make_screenshot_tool(context: ToolContext) -> AgentTool:
    """Create a permission-gated screenshot capture tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        gate = context.gate(tool_enabled=context.tools.playwright, safety_allowed=True)
        if gate is not None:
            result = AgentToolResult(
                tool_call_id="", name="screenshot", ok=False, content=gate, error=gate
            )
            _audit(context, "screenshot", arguments, result)
            return result
        target = str(arguments.get("target", ""))
        if "://" in target and not target.startswith("file:") and not context.safety.allow_network:
            reason = "network access is disabled (allow_network=false)"
            result = AgentToolResult(
                tool_call_id="", name="screenshot", ok=False, content=reason, error=reason
            )
            _audit(context, "screenshot", arguments, result)
            return result
        name = str(arguments.get("name") or f"shot_{datetime.now(UTC).strftime('%H%M%S_%f')}.png")
        out = _screenshots_dir(context) / name
        shot = await capture_screenshot(target, out)
        if shot.captured:
            result = AgentToolResult(
                tool_call_id="", name="screenshot", ok=True,
                content=f"captured screenshot -> {shot.path}", data={"path": shot.path},
            )
        else:
            reason = shot.skipped_reason or shot.error or "capture failed"
            result = AgentToolResult(
                tool_call_id="", name="screenshot", ok=False,
                content=f"screenshot unavailable: {reason}", error=reason,
            )
        _audit(context, "screenshot", arguments, result)
        return result

    return AgentTool(
        name="screenshot",
        description="Capture a screenshot of a URL or local HTML file (needs Playwright).",
        input_schema=_URL_SCHEMA,
        executor=execute,
        prompt_snippet="screenshot(target, name?): capture a screenshot as evidence.",
    )


def make_screenshot_eval_tool(context: ToolContext) -> AgentTool:
    """Create a permission-gated screenshot inspection tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        gate = context.gate(tool_enabled=context.tools.screenshot_eval, safety_allowed=True)
        if gate is not None:
            result = AgentToolResult(
                tool_call_id="", name="screenshot_eval", ok=False, content=gate, error=gate
            )
            _audit(context, "screenshot_eval", arguments, result)
            return result
        path = Path(str(arguments.get("path", "")))
        exists, description = _inspect_image(path)
        result = AgentToolResult(
            tool_call_id="", name="screenshot_eval", ok=exists,
            content=description, error=None if exists else description,
        )
        _audit(context, "screenshot_eval", arguments, result)
        return result

    return AgentTool(
        name="screenshot_eval",
        description="Inspect a captured screenshot (existence and dimensions).",
        input_schema=_EVAL_SCHEMA,
        executor=execute,
        prompt_snippet="screenshot_eval(path): inspect a screenshot artifact.",
    )
