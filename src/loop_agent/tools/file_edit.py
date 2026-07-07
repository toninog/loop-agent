"""Permission-gated filesystem tools (read / write / delete).

All paths are resolved relative to the workspace and rejected if they escape it
or match the safety path-denylist (``.env``, ``**/secrets/**``, ``auth/**`` ...).
Every call is recorded to the iteration's ``tool_calls.jsonl``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from loop_agent.core.persistence import append_jsonl
from loop_agent.core.workspace import denylist_match, relative_to_workspace
from loop_agent.logging.audit import ToolCallRecord
from loop_agent.tools.registry import ToolContext
from loop_agent.vendor.deltaflow_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
)
from loop_agent.vendor.deltaflow_agent.types import JSONValue

_PATH_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Workspace-relative path."}},
    "required": ["path"],
}

_WRITE_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Workspace-relative path."},
        "content": {"type": "string", "description": "Full file content to write."},
    },
    "required": ["path", "content"],
}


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


def _resolve_in_workspace(context: ToolContext, raw_path: str) -> tuple[Path | None, str | None]:
    """Resolve ``raw_path`` inside the workspace, applying the denylist.

    Returns ``(resolved_path, None)`` on success or ``(None, reason)`` on denial.
    """
    if not raw_path:
        return None, "empty path"
    candidate = (context.workspace / raw_path).resolve()
    relative = relative_to_workspace(candidate, context.workspace)
    if relative is None:
        return None, "path escapes the workspace"
    matched = denylist_match(relative, context.safety.path_denylist)
    if matched is not None:
        return None, f"path is denylisted by pattern {matched!r}"
    return candidate, None


def _fail(context: ToolContext, tool: str, arguments: Mapping[str, JSONValue],
          reason: str) -> AgentToolResult:
    result = AgentToolResult(
        tool_call_id="", name=tool, ok=False, content=f"{tool} denied: {reason}", error=reason
    )
    _audit(context, tool, arguments, result)
    return result


def make_file_read_tool(context: ToolContext) -> AgentTool:
    """Create a denylist-guarded file read tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        raw = str(arguments.get("path", ""))
        path, reason = _resolve_in_workspace(context, raw)
        if path is None:
            return _fail(context, "read_file", arguments, reason or "invalid path")
        if not path.is_file():
            return _fail(context, "read_file", arguments, "file does not exist")
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return _fail(context, "read_file", arguments, f"read error: {exc}")
        result = AgentToolResult(
            tool_call_id="", name="read_file", ok=True, content=content[: context.max_output_chars]
        )
        _audit(context, "read_file", arguments, result)
        return result

    return AgentTool(
        name="read_file",
        description="Read a UTF-8 text file from the workspace.",
        input_schema=_PATH_SCHEMA,
        executor=execute,
        prompt_snippet="read_file(path): read a workspace file.",
    )


def make_file_write_tool(context: ToolContext) -> AgentTool:
    """Create a denylist-guarded, workspace-confined file write tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        gate = context.gate(tool_enabled=context.tools.file_edit, safety_allowed=True)
        if gate is not None:
            return _fail(context, "write_file", arguments, gate)
        raw = str(arguments.get("path", ""))
        content = str(arguments.get("content", ""))
        path, reason = _resolve_in_workspace(context, raw)
        if path is None:
            return _fail(context, "write_file", arguments, reason or "invalid path")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            existed = path.is_file()
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            return _fail(context, "write_file", arguments, f"write error: {exc}")
        action = "updated" if existed else "created"
        result = AgentToolResult(
            tool_call_id="",
            name="write_file",
            ok=True,
            content=f"{action} {raw} ({len(content)} bytes)",
            data={"action": action, "bytes": len(content)},
        )
        _audit(context, "write_file", arguments, result)
        return result

    return AgentTool(
        name="write_file",
        description="Create or overwrite a workspace file with the given content.",
        input_schema=_WRITE_SCHEMA,
        executor=execute,
        prompt_snippet="write_file(path, content): create/overwrite a workspace file.",
    )


def make_file_delete_tool(context: ToolContext) -> AgentTool:
    """Create a gated, denylist-guarded file delete tool."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        gate = context.gate(
            tool_enabled=context.tools.file_delete,
            safety_allowed=context.safety.allow_file_delete,
        )
        if gate is not None:
            return _fail(context, "delete_file", arguments, gate)
        raw = str(arguments.get("path", ""))
        path, reason = _resolve_in_workspace(context, raw)
        if path is None:
            return _fail(context, "delete_file", arguments, reason or "invalid path")
        if not context.confirm_destructive(f"delete_file: {raw}"):
            return _fail(context, "delete_file", arguments, "deletion requires confirmation")
        if not path.is_file():
            return _fail(context, "delete_file", arguments, "file does not exist")
        try:
            path.unlink()
        except OSError as exc:
            return _fail(context, "delete_file", arguments, f"delete error: {exc}")
        result = AgentToolResult(
            tool_call_id="", name="delete_file", ok=True, content=f"deleted {raw}"
        )
        _audit(context, "delete_file", arguments, result)
        return result

    return AgentTool(
        name="delete_file",
        description="Delete a workspace file (requires file_delete permission).",
        input_schema=_PATH_SCHEMA,
        executor=execute,
        prompt_snippet="delete_file(path): delete a workspace file.",
    )
