"""Permission-gated shell tool with full command auditing.

Every invocation records command, working directory, start/end time, exit code,
stdout, and stderr to the iteration's ``tool_calls.jsonl`` and writes the raw
output to ``command_outputs/``. Disabled or denied commands are recorded with
``allowed=False`` and never executed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime

from loop_agent.core.persistence import append_jsonl, write_text
from loop_agent.logging.audit import CommandRecord
from loop_agent.tools.registry import ToolContext
from loop_agent.vendor.deltaflow_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
)
from loop_agent.vendor.deltaflow_agent.types import JSONValue

_DESTRUCTIVE_MARKERS = (
    "rm -rf",
    "rm -fr",
    "git push --force",
    "git push -f",
    "git reset --hard",
    "git clean -f",
    "drop table",
    "drop database",
    "mkfs",
    "dd if=",
    ":(){",
    "shutdown",
    "reboot",
)

SHELL_INPUT_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "description": "The shell command to run."},
    },
    "required": ["command"],
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def looks_destructive(command: str) -> bool:
    """Heuristic: does the command look destructive/irreversible?"""
    lowered = command.lower()
    return any(marker in lowered for marker in _DESTRUCTIVE_MARKERS)


def _command_policy_denial(context: ToolContext, command: str) -> str | None:
    safety = context.safety
    if safety.denied_commands:
        for token in safety.denied_commands:
            if token and token in command:
                return f"command matches denied pattern: {token!r}"
    if safety.allowed_commands:
        stripped = command.strip()
        allowed = any(token and stripped.startswith(token) for token in safety.allowed_commands)
        if not allowed:
            return "command is not in the configured allowlist"
    return None


def make_shell_tool(context: ToolContext) -> AgentTool:
    """Create a gated, audited shell tool bound to ``context``."""

    async def execute(
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
    ) -> AgentToolResult:
        command = str(arguments.get("command", "")).strip()
        start = _now()

        def deny(reason: str) -> AgentToolResult:
            record = CommandRecord(
                command=command,
                working_dir=str(context.workspace),
                start_time=start,
                end_time=_now(),
                exit_code=None,
                allowed=False,
                denied_reason=reason,
            )
            append_jsonl(context.audit_path, record.model_dump(mode="json"))
            return AgentToolResult(
                tool_call_id="",
                name="shell",
                ok=False,
                content=f"Command denied: {reason}",
                error=reason,
            )

        if not command:
            return deny("empty command")

        gate = context.gate(
            tool_enabled=context.tools.shell,
            safety_allowed=context.safety.allow_shell_commands,
        )
        if gate is not None:
            return deny(gate)

        policy = _command_policy_denial(context, command)
        if policy is not None:
            return deny(policy)

        if looks_destructive(command) and not context.confirm_destructive(
            f"shell: {command}"
        ):
            return deny("destructive command requires confirmation")

        try:
            result = await _run_command(command, context)
        except Exception as exc:  # noqa: BLE001 - subprocess isolation boundary
            return deny(f"execution error: {exc}")

        return result

    return AgentTool(
        name="shell",
        description="Run a shell command in the workspace and capture its output.",
        input_schema=SHELL_INPUT_SCHEMA,
        executor=execute,
        prompt_snippet="shell(command): run a command in the workspace.",
    )


async def _run_command(command: str, context: ToolContext) -> AgentToolResult:
    start = _now()
    process = await asyncio.create_subprocess_shell(
        command,
        cwd=str(context.workspace),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    timed_out = False
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            process.communicate(), timeout=context.max_command_runtime_seconds
        )
    except TimeoutError:
        timed_out = True
        process.kill()
        stdout_b, stderr_b = await process.communicate()

    stdout = stdout_b.decode(errors="replace")
    stderr = stderr_b.decode(errors="replace")
    exit_code = process.returncode
    end = _now()

    record = CommandRecord(
        command=command,
        working_dir=str(context.workspace),
        start_time=start,
        end_time=end,
        exit_code=exit_code,
        stdout=stdout[: context.max_output_chars],
        stderr=stderr[: context.max_output_chars],
        timed_out=timed_out,
        allowed=True,
    )
    append_jsonl(context.audit_path, record.model_dump(mode="json"))

    # Persist full raw output to command_outputs/ for later inspection.
    stamp = datetime.now(UTC).strftime("%H%M%S_%f")
    write_text(
        context.command_outputs_dir / f"cmd_{stamp}.txt",
        f"$ {command}\n\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n"
        f"exit_code={exit_code} timed_out={timed_out}\n",
    )

    ok = (exit_code == 0) and not timed_out
    summary = _summarize(command, stdout, stderr, exit_code, timed_out, context.max_output_chars)
    return AgentToolResult(
        tool_call_id="",
        name="shell",
        ok=ok,
        content=summary,
        data={"exit_code": exit_code, "timed_out": timed_out},
        error=None if ok else f"exit_code={exit_code} timed_out={timed_out}",
    )


def _summarize(
    command: str,
    stdout: str,
    stderr: str,
    exit_code: int | None,
    timed_out: bool,
    limit: int,
) -> str:
    parts = [f"$ {command}", f"exit_code={exit_code} timed_out={timed_out}"]
    if stdout.strip():
        parts.append("stdout:\n" + stdout[:limit])
    if stderr.strip():
        parts.append("stderr:\n" + stderr[:limit])
    return "\n".join(parts)
