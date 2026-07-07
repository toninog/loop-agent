"""Structured audit records for tool and command usage.

These models are persisted (as jsonl) alongside each agent iteration and judge
evaluation so every tool call and shell command leaves a complete, inspectable
trail: command, working directory, start/end time, exit code, stdout, stderr.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from loop_agent.core.persistence import append_jsonl


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


class CommandRecord(BaseModel):
    """A fully-audited shell command execution."""

    model_config = ConfigDict(extra="ignore")

    command: str
    working_dir: str
    start_time: str
    end_time: str
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    allowed: bool = True
    denied_reason: str | None = None


class ToolCallRecord(BaseModel):
    """An audited tool invocation and its result."""

    model_config = ConfigDict(extra="ignore")

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    content: str = ""
    error: str | None = None
    timestamp: str = Field(default_factory=_utcnow_iso)


def record_tool_call(path: str | Path, record: ToolCallRecord) -> None:
    """Append a tool-call record to a ``tool_calls.jsonl`` file."""
    append_jsonl(path, record.model_dump(mode="json"))


def record_command(path: str | Path, record: CommandRecord) -> None:
    """Append a command record to a ``tool_calls.jsonl`` (or dedicated) file."""
    append_jsonl(path, record.model_dump(mode="json"))
