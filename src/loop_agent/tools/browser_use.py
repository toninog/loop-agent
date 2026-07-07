"""browser-use agent tool: drives a real browser with natural-language tasks.

Uses the ``browser_use`` package's built-in ``ChatOpenAI`` adapter so it works
with any OpenAI-compatible endpoint (OpenAI, Together, local). When the package
or its browser runtime is unavailable, degrades gracefully to a non-fatal skip.

The tool reads the agent quadrant's model config to build the browser_use LLM so
it shares the same provider/key/base_url as the orchestrated agent (unless a
separate ``BROWSER_USE_MODEL`` env var is set for override).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from loop_agent.core.persistence import append_jsonl, write_text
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
        "task": {
            "type": "string",
            "description": (
                "Natural-language browser task "
                "(e.g. 'go to example.com and download all video links')."
            ),
        },
        "max_steps": {
            "type": "integer",
            "description": "Maximum browser steps (default 50).",
        },
    },
    "required": ["task"],
}


@dataclass(frozen=True, slots=True)
class BrowserUseResult:
    """Result of a browser-use task attempt."""

    ran: bool
    ok: bool
    output: str = ""
    skipped_reason: str | None = None
    error: str | None = None


def _browser_use_available() -> bool:
    try:
        from browser_use import Agent  # noqa: F401, PLC0415
        from browser_use.llm.openai.chat import ChatOpenAI  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def _build_llm(context: ToolContext) -> object | None:
    """Build the browser_use ChatOpenAI LLM from the agent's model config or env."""
    try:
        from browser_use.llm.openai.chat import ChatOpenAI  # noqa: PLC0415
    except ImportError:
        return None

    # Allow env-level override for a dedicated browser model.
    model = os.environ.get("BROWSER_USE_MODEL", "gpt-4o-mini")
    api_key = os.environ.get("BROWSER_USE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("BROWSER_USE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        return None

    kwargs: dict[str, object] = {
        "model": model,
        "api_key": api_key,
        "temperature": 0.1,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)  # type: ignore[return-value]


async def run_browser_task(
    task: str,
    *,
    context: ToolContext | None = None,
    max_steps: int = 50,
) -> BrowserUseResult:
    """Run a browser-use task if the dependency and LLM are available."""
    if not _browser_use_available():
        return BrowserUseResult(ran=False, ok=False, skipped_reason="browser_use not installed")

    from browser_use import Agent  # noqa: PLC0415

    llm = _build_llm(context) if context else None
    if llm is None:
        return BrowserUseResult(
            ran=False, ok=False,
            skipped_reason=(
                "no API key available for browser_use LLM "
                "(set OPENAI_API_KEY or BROWSER_USE_API_KEY)"
            ),
        )

    try:
        agent: object = Agent(task=task, llm=llm)  # type: ignore[arg-type]
        history = await agent.run(max_steps=max_steps)  # type: ignore[attr-defined]
        final = history.final_result() if hasattr(history, "final_result") else str(history)
        output = str(final) if final else "Task completed (no explicit output)."
        return BrowserUseResult(ran=True, ok=True, output=output)
    except Exception as exc:  # noqa: BLE001 - browser automation isolation boundary
        return BrowserUseResult(ran=True, ok=False, error=f"{type(exc).__name__}: {exc}")


def make_browser_tool(context: ToolContext) -> AgentTool:
    """Create a permission-gated browser-use tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        gate = context.gate(
            tool_enabled=context.tools.browser,
            safety_allowed=context.safety.allow_network,
        )
        if gate is not None:
            result = AgentToolResult(
                tool_call_id="", name="browser", ok=False, content=gate, error=gate
            )
            _audit(context, arguments, result)
            return result

        task = str(arguments.get("task", ""))
        max_steps = int(str(arguments.get("max_steps") or 50))
        outcome = await run_browser_task(task, context=context, max_steps=max_steps)

        if outcome.ok:
            # Persist the browser output for evidence.
            if context.command_outputs_dir:
                write_text(
                    context.command_outputs_dir / "browser_output.txt",
                    f"task: {task}\n\n{outcome.output}",
                )
            result = AgentToolResult(
                tool_call_id="", name="browser", ok=True,
                content=outcome.output[:context.max_output_chars],
            )
        else:
            reason = outcome.skipped_reason or outcome.error or "browser task failed"
            result = AgentToolResult(
                tool_call_id="", name="browser", ok=False,
                content=f"browser: {reason}", error=reason,
            )
        _audit(context, arguments, result)
        return result

    return AgentTool(
        name="browser",
        description=(
            "Run a natural-language browser task using browser-use "
            "(e.g. navigate a site, click links, download files). Needs browser_use + API key."
        ),
        input_schema=_SCHEMA,
        executor=execute,
        prompt_snippet="browser(task, max_steps?): drive a browser with a natural-language task.",
    )


def _audit(
    context: ToolContext, arguments: Mapping[str, JSONValue], result: AgentToolResult
) -> None:
    record = ToolCallRecord(
        tool="browser",
        arguments=dict(arguments),
        ok=result.ok,
        content=result.content[: context.max_output_chars],
        error=result.error,
    )
    append_jsonl(context.audit_path, record.model_dump(mode="json"))
