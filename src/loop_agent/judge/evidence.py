"""Evidence bundle: the ONLY information the Judge is allowed to see.

Context-separation guarantee: the builder takes the agent's *final output* and
*produced artifacts/diffs/command outputs* -- never the agent's harness
transcript, hidden reasoning, or private scratchpad. There is deliberately no
parameter through which conversational context could flow to the Judge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from loop_agent.core.persistence import read_jsonl
from loop_agent.core.workspace import relative_to_workspace
from loop_agent.goal.schema import GoalSpec

_PREVIEW_CHARS = 2000
_STDOUT_TAIL = 1500


class ArtifactEvidence(BaseModel):
    """Evidence about a single expected artifact."""

    model_config = ConfigDict(extra="ignore")

    path: str
    exists: bool
    preview: str = ""


class CommandEvidence(BaseModel):
    """A command's outcome, drawn from the audited tool calls."""

    model_config = ConfigDict(extra="ignore")

    command: str
    exit_code: int | None = None
    ok: bool = True
    stdout_tail: str = ""
    stderr_tail: str = ""


class EvidenceBundle(BaseModel):
    """The allowed evidence for a judge evaluation."""

    model_config = ConfigDict(extra="ignore")

    original_goal: str = ""
    normalized_goal: str = ""
    end_state: str = ""
    constraints: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    evidence_required: list[str] = Field(default_factory=list)
    agent_final_output: str = ""
    diff: str = ""
    artifacts: list[ArtifactEvidence] = Field(default_factory=list)
    command_outputs: list[CommandEvidence] = Field(default_factory=list)
    deterministic_results: str = ""

    def to_prompt(self) -> str:
        """Render the bundle as text for the judge's reasoning step."""
        lines = [
            f"ORIGINAL GOAL: {self.original_goal}",
            f"NORMALIZED GOAL: {self.normalized_goal}",
            f"END STATE: {self.end_state}",
            _list_block("CONSTRAINTS", self.constraints),
            _list_block("SUCCESS CRITERIA", self.success_criteria),
            _list_block("EVIDENCE REQUIRED", self.evidence_required),
            "",
            "AGENT FINAL RESPONSE (self-reported; verify independently):",
            self.agent_final_output or "(none)",
            "",
            "WORKSPACE DIFF:",
            self.diff or "(no diff)",
        ]
        if self.artifacts:
            lines.append("\nARTIFACTS:")
            for artifact in self.artifacts:
                status = "present" if artifact.exists else "MISSING"
                lines.append(f"- {artifact.path} [{status}]")
                if artifact.preview:
                    lines.append(f"  preview:\n{_indent(artifact.preview)}")
        if self.command_outputs:
            lines.append("\nCOMMAND OUTPUTS:")
            for command in self.command_outputs:
                lines.append(
                    f"- $ {command.command} -> exit={command.exit_code} ok={command.ok}"
                )
                if command.stdout_tail:
                    lines.append(f"  stdout:\n{_indent(command.stdout_tail)}")
                if command.stderr_tail:
                    lines.append(f"  stderr:\n{_indent(command.stderr_tail)}")
        if self.deterministic_results:
            lines.append("\nDETERMINISTIC CHECK RESULTS (run by the judge):")
            lines.append(self.deterministic_results)
        return "\n".join(lines)


def _list_block(title: str, items: list[str]) -> str:
    if not items:
        return f"{title}: (none)"
    return f"{title}:\n" + "\n".join(f"- {item}" for item in items)


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


def build_evidence_bundle(
    goal_spec: GoalSpec,
    agent_final_output: str,
    *,
    iteration_dir: Path,
    workspace: Path,
) -> EvidenceBundle:
    """Assemble an :class:`EvidenceBundle` from artifacts only (no transcript)."""
    diff = _read_if_exists(iteration_dir / "diffs.patch")
    artifacts = [
        _artifact_evidence(workspace, relative)
        for relative in goal_spec.expected_artifacts
    ]
    command_outputs = _command_evidence(iteration_dir / "tool_calls.jsonl")
    return EvidenceBundle(
        original_goal=goal_spec.original_goal,
        normalized_goal=goal_spec.normalized_goal,
        end_state=goal_spec.end_state,
        constraints=list(goal_spec.constraints),
        success_criteria=list(goal_spec.success_criteria),
        evidence_required=list(goal_spec.evidence_required),
        agent_final_output=agent_final_output,
        diff=diff,
        artifacts=artifacts,
        command_outputs=command_outputs,
    )


def _read_if_exists(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _artifact_evidence(workspace: Path, relative: str) -> ArtifactEvidence:
    candidate = (workspace / relative).resolve()
    inside = relative_to_workspace(candidate, workspace) is not None
    if inside and candidate.is_file():
        try:
            preview = candidate.read_text(encoding="utf-8", errors="replace")[:_PREVIEW_CHARS]
        except OSError:
            preview = ""
        return ArtifactEvidence(path=relative, exists=True, preview=preview)
    return ArtifactEvidence(path=relative, exists=False)


def _command_evidence(tool_calls_path: Path) -> list[CommandEvidence]:
    evidence: list[CommandEvidence] = []
    for record in read_jsonl(tool_calls_path):
        if "command" not in record:
            continue
        evidence.append(
            CommandEvidence(
                command=str(record.get("command", "")),
                exit_code=_as_int(record.get("exit_code")),
                ok=bool(record.get("exit_code") == 0) and not record.get("timed_out", False),
                stdout_tail=str(record.get("stdout", ""))[-_STDOUT_TAIL:],
                stderr_tail=str(record.get("stderr", ""))[-_STDOUT_TAIL:],
            )
        )
    return evidence


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
