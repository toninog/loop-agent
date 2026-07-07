"""Tests for provider builder, workspace safety, and gated tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from loop_agent.core.config import ModelConfig, SafetyConfig, ToolPermissions, WorkspaceConfig
from loop_agent.core.persistence import read_jsonl
from loop_agent.core.providers import ProviderConfigError, build_provider
from loop_agent.core.workspace import denylist_match, resolve_workspace
from loop_agent.tools.registry import ToolContext, build_agent_tools
from loop_agent.tools.shell import looks_destructive, make_shell_tool
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

# ---- provider builder ----

def test_build_fake_provider() -> None:
    provider = build_provider(ModelConfig(provider="fake", name="x"))
    assert isinstance(provider, FakeProvider)


def test_build_openai_requires_key() -> None:
    model = ModelConfig(provider="openai_compatible", api_key_env="MY_KEY")
    with pytest.raises(ProviderConfigError):
        build_provider(model, env={})
    provider = build_provider(model, env={"MY_KEY": "sk-test"})
    assert provider is not None


def test_build_anthropic_requires_key() -> None:
    model = ModelConfig(provider="anthropic", api_key_env="A_KEY")
    with pytest.raises(ProviderConfigError):
        build_provider(model, env={})
    assert build_provider(model, env={"A_KEY": "sk-ant"}) is not None


# ---- workspace + denylist ----

def test_resolve_workspace_defaults_to_cwd(tmp_path: Path) -> None:
    resolved = resolve_workspace(WorkspaceConfig(), cwd=tmp_path)
    assert resolved == tmp_path.resolve()


def test_resolve_workspace_override_wins(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    resolved = resolve_workspace(
        WorkspaceConfig(path=str(tmp_path)), override=str(other), cwd=tmp_path
    )
    assert resolved == other.resolve()


def test_denylist_matches_sensitive_paths() -> None:
    denylist = list(SafetyConfig().path_denylist)
    assert denylist_match(".env", denylist) is not None
    assert denylist_match("app/secrets/token.txt", denylist) is not None
    assert denylist_match("auth/login.py", denylist) is not None
    assert denylist_match("payments/charge.py", denylist) is not None
    assert denylist_match("src/app.py", denylist) is None


# ---- gated tools ----

def _context(
    tmp_path: Path, tools: ToolPermissions, safety: SafetyConfig | None = None
) -> ToolContext:
    audit = tmp_path / "tool_calls.jsonl"
    outputs = tmp_path / "command_outputs"
    outputs.mkdir(exist_ok=True)
    return ToolContext(
        workspace=tmp_path,
        tools=tools,
        safety=safety or SafetyConfig(),
        audit_path=audit,
        command_outputs_dir=outputs,
        max_command_runtime_seconds=15.0,
    )


async def test_shell_denied_when_disabled(tmp_path: Path) -> None:
    context = _context(tmp_path, ToolPermissions(shell=False))
    tool = make_shell_tool(context)
    result = await tool.execute({"command": "echo hi"})
    assert result.ok is False
    assert "disabled" in (result.error or "")
    logged = read_jsonl(context.audit_path)
    assert logged[-1]["allowed"] is False


async def test_shell_runs_and_logs_command(tmp_path: Path) -> None:
    context = _context(tmp_path, ToolPermissions(shell=True))
    tool = make_shell_tool(context)
    result = await tool.execute({"command": "echo hello-loop"})
    assert result.ok is True
    assert "hello-loop" in result.content
    logged = read_jsonl(context.audit_path)
    record = logged[-1]
    assert record["command"] == "echo hello-loop"
    assert record["exit_code"] == 0
    assert "hello-loop" in record["stdout"]
    assert record["working_dir"] == str(tmp_path)
    assert record["start_time"] and record["end_time"]
    # Raw output persisted too.
    assert any(context.command_outputs_dir.glob("cmd_*.txt"))


async def test_shell_nonzero_exit_is_not_ok(tmp_path: Path) -> None:
    context = _context(tmp_path, ToolPermissions(shell=True))
    tool = make_shell_tool(context)
    result = await tool.execute({"command": "exit 3"})
    assert result.ok is False
    logged = read_jsonl(context.audit_path)
    assert logged[-1]["exit_code"] == 3


async def test_shell_destructive_blocked_without_confirmation(tmp_path: Path) -> None:
    context = _context(tmp_path, ToolPermissions(shell=True))
    tool = make_shell_tool(context)
    result = await tool.execute({"command": "rm -rf /tmp/whatever"})
    assert result.ok is False
    assert "confirmation" in (result.error or "")
    assert looks_destructive("rm -rf x") is True


async def test_file_write_denylist_blocks_env(tmp_path: Path) -> None:
    registry = build_agent_tools(_context(tmp_path, ToolPermissions(file_edit=True)))
    write = next(t for t in registry.tools if t.name == "write_file")
    result = await write.execute({"path": ".env", "content": "SECRET=1"})
    assert result.ok is False
    assert "denylist" in (result.error or "")
    assert not (tmp_path / ".env").exists()


async def test_file_write_and_read_roundtrip(tmp_path: Path) -> None:
    registry = build_agent_tools(_context(tmp_path, ToolPermissions(file_edit=True)))
    write = next(t for t in registry.tools if t.name == "write_file")
    read = next(t for t in registry.tools if t.name == "read_file")
    wrote = await write.execute({"path": "src/app.py", "content": "print('hi')\n"})
    assert wrote.ok is True
    assert (tmp_path / "src" / "app.py").read_text() == "print('hi')\n"
    got = await read.execute({"path": "src/app.py"})
    assert got.ok is True
    assert "print('hi')" in got.content


async def test_file_write_escape_blocked(tmp_path: Path) -> None:
    registry = build_agent_tools(_context(tmp_path, ToolPermissions(file_edit=True)))
    write = next(t for t in registry.tools if t.name == "write_file")
    result = await write.execute({"path": "../escape.txt", "content": "x"})
    assert result.ok is False
    assert "escape" in (result.error or "")


async def test_file_delete_gated(tmp_path: Path) -> None:
    # file_delete disabled by default -> tool not even registered.
    registry = build_agent_tools(
        _context(tmp_path, ToolPermissions(file_edit=True, file_delete=False))
    )
    assert "delete_file" not in registry.names()

    # Enabled + allowed + auto-confirm.
    target = tmp_path / "gone.txt"
    target.write_text("bye")
    context = _context(
        tmp_path,
        ToolPermissions(file_delete=True),
        SafetyConfig(allow_file_delete=True, require_confirmation_for_destructive_actions=False),
    )
    registry = build_agent_tools(context)
    delete = next(t for t in registry.tools if t.name == "delete_file")
    result = await delete.execute({"path": "gone.txt"})
    assert result.ok is True
    assert not target.exists()
