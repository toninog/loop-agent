"""Permission-gated tool registry.

A :class:`ToolContext` carries everything a tool needs to enforce boundaries:
the active workspace, the per-quadrant tool permissions and safety config, and
the audit path where every call is logged. Tool factories consult the context
before doing anything, so a disabled or denied action returns a structured
failure (recorded in the audit log) instead of executing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from loop_agent.core.config import SafetyConfig, ToolPermissions
from loop_agent.vendor.deltaflow_agent.tools import AgentTool

# A confirmation hook for destructive actions. Returns True to allow.
ConfirmCallback = Callable[[str], bool]


@dataclass(slots=True)
class ToolContext:
    """Shared execution context and boundary enforcement for tools."""

    workspace: Path
    tools: ToolPermissions
    safety: SafetyConfig
    audit_path: Path
    command_outputs_dir: Path
    max_command_runtime_seconds: float = 120.0
    confirm: ConfirmCallback | None = None
    max_output_chars: int = 20_000
    screenshots_dir: Path | None = None

    def gate(self, *, tool_enabled: bool, safety_allowed: bool) -> str | None:
        """Return a denial reason if the action is not permitted, else None."""
        if not tool_enabled:
            return "tool disabled by configuration"
        if not safety_allowed:
            return "action blocked by safety configuration"
        return None

    def confirm_destructive(self, description: str) -> bool:
        """Return whether a destructive action may proceed."""
        if not self.safety.require_confirmation_for_destructive_actions:
            return True
        if self.confirm is None:
            return False
        return bool(self.confirm(description))


@dataclass(slots=True)
class ToolRegistry:
    """Holds the assembled, permission-gated tools for a quadrant."""

    context: ToolContext
    tools: list[AgentTool] = field(default_factory=list)

    def names(self) -> list[str]:
        return [tool.name for tool in self.tools]


def build_agent_tools(context: ToolContext) -> ToolRegistry:
    """Assemble the enabled tools for an agent/judge quadrant.

    Disabled tools are omitted from the registry entirely so the model cannot
    invoke them; each included tool ALSO self-guards at execution time (defence
    in depth) and records every call to the audit log.
    """
    # Imported lazily to avoid a circular import (tools import the registry).
    from loop_agent.tools.browser_use import make_browser_tool
    from loop_agent.tools.file_edit import (
        make_file_delete_tool,
        make_file_read_tool,
        make_file_write_tool,
    )
    from loop_agent.tools.playwright_runner import make_playwright_tool
    from loop_agent.tools.screenshots import make_screenshot_eval_tool, make_screenshot_tool
    from loop_agent.tools.shell import make_shell_tool

    perms = context.tools
    tools: list[AgentTool] = []

    if perms.shell:
        tools.append(make_shell_tool(context))
    # Reading is always useful and is denylist-guarded; include it whenever the
    # quadrant is allowed to touch files at all.
    if perms.file_edit or perms.file_delete:
        tools.append(make_file_read_tool(context))
    if perms.file_edit:
        tools.append(make_file_write_tool(context))
    if perms.file_delete:
        tools.append(make_file_delete_tool(context))
    if perms.playwright:
        tools.append(make_playwright_tool(context))
        tools.append(make_screenshot_tool(context))
    if perms.screenshot_eval:
        tools.append(make_screenshot_eval_tool(context))
    if perms.browser:
        tools.append(make_browser_tool(context))

    return ToolRegistry(context=context, tools=tools)
