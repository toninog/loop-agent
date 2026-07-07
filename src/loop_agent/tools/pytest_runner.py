"""Deterministic pytest runner used by the Judge for verification.

Runs pytest as a subprocess in the workspace and returns a structured result.
Degrades gracefully: if pytest is not installed or errors, that is reported
rather than raised.
"""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from pathlib import Path

from loop_agent.core.persistence import write_text


@dataclass(frozen=True, slots=True)
class PytestResult:
    """Outcome of a pytest run."""

    ran: bool
    ok: bool
    exit_code: int | None
    output: str
    skipped_reason: str | None = None


async def run_pytest(
    workspace: Path,
    *,
    args: list[str] | None = None,
    timeout_seconds: float = 300.0,
    output_dir: Path | None = None,
) -> PytestResult:
    """Run pytest in ``workspace`` and capture its combined output."""
    if shutil.which("pytest") is None and shutil.which("python") is None:
        return PytestResult(
            ran=False, ok=False, exit_code=None, output="", skipped_reason="pytest not available"
        )

    command = ["pytest", *(args or ["-q"])]
    if shutil.which("pytest") is None:
        command = ["python", "-m", "pytest", *(args or ["-q"])]

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(workspace),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout_b, _ = await asyncio.wait_for(process.communicate(), timeout=timeout_seconds)
        except TimeoutError:
            process.kill()
            await process.communicate()
            return PytestResult(
                ran=True, ok=False, exit_code=None, output="pytest timed out",
                skipped_reason="timeout",
            )
    except (OSError, ValueError) as exc:
        return PytestResult(
            ran=False, ok=False, exit_code=None, output=str(exc),
            skipped_reason=f"could not launch pytest: {exc}",
        )

    output = stdout_b.decode(errors="replace")
    exit_code = process.returncode
    if output_dir is not None:
        write_text(output_dir / "pytest.txt", output)
    return PytestResult(ran=True, ok=exit_code == 0, exit_code=exit_code, output=output)
