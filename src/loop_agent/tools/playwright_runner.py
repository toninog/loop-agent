"""Playwright-based navigation/validation tool with graceful degradation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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

_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "description": "http(s) URL or workspace file path."},
    },
    "required": ["target"],
}


@dataclass(frozen=True, slots=True)
class PlaywrightResult:
    """Result of a Playwright navigation attempt."""

    ran: bool
    ok: bool
    title: str | None = None
    skipped_reason: str | None = None
    error: str | None = None


async def run_playwright(target: str, *, timeout_seconds: float = 30.0) -> PlaywrightResult:
    """Navigate to ``target`` and return the page title, if Playwright is present."""
    try:
        from playwright.async_api import async_playwright  # noqa: PLC0415
    except ImportError:
        return PlaywrightResult(ran=False, ok=False, skipped_reason="playwright not installed")

    url = target if "://" in target else Path(target).resolve().as_uri()
    try:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page()
            await page.goto(url, timeout=timeout_seconds * 1000)
            title = await page.title()
            await browser.close()
    except Exception as exc:  # noqa: BLE001 - browser automation isolation boundary
        return PlaywrightResult(ran=True, ok=False, error=f"{type(exc).__name__}: {exc}")
    return PlaywrightResult(ran=True, ok=True, title=title)


def make_playwright_tool(context: ToolContext) -> AgentTool:
    """Create a permission-gated Playwright navigation tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        gate = context.gate(tool_enabled=context.tools.playwright, safety_allowed=True)
        if gate is None:
            target = str(arguments.get("target", ""))
            if (
                "://" in target
                and not target.startswith("file:")
                and not context.safety.allow_network
            ):
                gate = "network access is disabled (allow_network=false)"
        if gate is not None:
            result = AgentToolResult(
                tool_call_id="", name="playwright", ok=False, content=gate, error=gate
            )
            _audit(context, arguments, result)
            return result

        outcome = await run_playwright(str(arguments.get("target", "")))
        if outcome.ok:
            result = AgentToolResult(
                tool_call_id="", name="playwright", ok=True,
                content=f"navigated; page title: {outcome.title}",
                data={"title": outcome.title},
            )
        else:
            reason = outcome.skipped_reason or outcome.error or "navigation failed"
            result = AgentToolResult(
                tool_call_id="", name="playwright", ok=False,
                content=f"playwright unavailable: {reason}", error=reason,
            )
        _audit(context, arguments, result)
        return result

    return AgentTool(
        name="playwright",
        description=(
            "Navigate to a URL/file and read its title for UI validation "
            "(needs Playwright)."
        ),
        input_schema=_SCHEMA,
        executor=execute,
        prompt_snippet="playwright(target): open a page and read its title.",
    )


def _audit(context: ToolContext, arguments: Mapping[str, JSONValue],
           result: AgentToolResult) -> None:
    record = ToolCallRecord(
        tool="playwright",
        arguments=dict(arguments),
        ok=result.ok,
        content=result.content[: context.max_output_chars],
        error=result.error,
    )
    append_jsonl(context.audit_path, record.model_dump(mode="json"))
