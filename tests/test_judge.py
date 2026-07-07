"""Tests for evidence bundle, Judge schema/evaluator, and pytest runner."""

from __future__ import annotations

import json
from pathlib import Path

from loop_agent.core.config import JudgeConfig, LoopLimits, ToolPermissions
from loop_agent.core.persistence import append_jsonl, create_run, ensure_iteration_dir
from loop_agent.goal.schema import GoalSpec
from loop_agent.judge.evaluator import Judge
from loop_agent.judge.evidence import EvidenceBundle, build_evidence_bundle
from loop_agent.judge.schema import JudgeReport
from loop_agent.tools.pytest_runner import PytestResult, run_pytest
from loop_agent.vendor.deltaflow_agent.messages import AssistantMessage
from loop_agent.vendor.deltaflow_ai.events import (
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
)
from loop_agent.vendor.deltaflow_ai.fake import FakeProvider

SPEC = GoalSpec(
    original_goal="create greeting",
    normalized_goal="Create greeting.txt with 'hello'",
    constraints=["do not touch auth/"],
    success_criteria=["greeting.txt contains 'hello'"],
    evidence_required=["file contents"],
    expected_artifacts=["greeting.txt"],
)

PASS_REPORT = {
    "status": "pass",
    "summary": "greeting.txt exists with 'hello'",
    "evidence_checked": ["greeting.txt preview"],
    "tests_run": [],
    "screenshots_reviewed": [],
    "constraints_checked": ["auth/ untouched"],
    "failures": [],
    "required_fixes": [],
    "confidence": "high",
}

FAIL_REPORT = {
    "status": "fail",
    "summary": "greeting.txt missing",
    "failures": ["greeting.txt not present"],
    "required_fixes": ["create greeting.txt with 'hello'"],
    "confidence": "high",
}


def _stream(content: str) -> list[ProviderEvent]:
    return [
        ProviderResponseStartEvent(model="fake"),
        ProviderResponseEndEvent(message=AssistantMessage(content=content)),
    ]


def _judge_config(pytest_enabled: bool = False, retries: int = 2) -> JudgeConfig:
    return JudgeConfig(
        tools=ToolPermissions(pytest=pytest_enabled, file_edit=False, shell=False),
        limits=LoopLimits(max_judge_retries=retries),
    )


# ---- evidence bundle / context separation ----

def test_evidence_bundle_excludes_agent_transcript(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "greeting.txt").write_text("hello")
    paths = create_run(tmp_path / ".runs", run_id="ev")
    it_dir = ensure_iteration_dir(paths, 1)
    (it_dir / "diffs.patch").write_text("+hello\n")
    # A transcript file that MUST NOT leak into the bundle.
    (it_dir / "transcript.json").write_text(json.dumps({"hidden": "HIDDEN_REASONING_TOKEN"}))
    # A command record IS allowed evidence.
    append_jsonl(
        it_dir / "tool_calls.jsonl",
        {"command": "cat greeting.txt", "exit_code": 0, "stdout": "hello", "stderr": ""},
    )

    bundle = build_evidence_bundle(
        SPEC, "I created greeting.txt", iteration_dir=it_dir, workspace=workspace
    )
    prompt = bundle.to_prompt()
    dumped = json.dumps(bundle.model_dump(mode="json"))

    # Allowed evidence present.
    assert bundle.artifacts[0].exists is True
    assert "hello" in bundle.artifacts[0].preview
    assert bundle.command_outputs[0].command == "cat greeting.txt"
    assert "+hello" in bundle.diff
    # Disallowed hidden reasoning absent from every rendering.
    assert "HIDDEN_REASONING_TOKEN" not in prompt
    assert "HIDDEN_REASONING_TOKEN" not in dumped


def test_evidence_bundle_marks_missing_artifacts(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    paths = create_run(tmp_path / ".runs", run_id="ev2")
    it_dir = ensure_iteration_dir(paths, 1)
    bundle = build_evidence_bundle(SPEC, "done", iteration_dir=it_dir, workspace=workspace)
    assert bundle.artifacts[0].exists is False


# ---- judge verdicts ----

def _bundle() -> EvidenceBundle:
    return EvidenceBundle(original_goal="g", success_criteria=["c"], agent_final_output="did it")


async def test_judge_passes(tmp_path: Path) -> None:
    provider = FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))])
    judge = Judge(provider, config=_judge_config(), workspace=tmp_path)
    result = await judge.evaluate(_bundle())
    assert result.error is None
    assert result.report.passed is True
    assert result.report.confidence == "high"


async def test_judge_fails_with_feedback(tmp_path: Path) -> None:
    provider = FakeProvider(streams=[_stream(json.dumps(FAIL_REPORT))])
    judge = Judge(provider, config=_judge_config(), workspace=tmp_path)
    result = await judge.evaluate(_bundle())
    assert result.report.passed is False
    feedback = result.report.feedback()
    assert "greeting.txt not present" in feedback
    assert "create greeting.txt" in feedback


async def test_judge_retries_then_parses(tmp_path: Path) -> None:
    provider = FakeProvider(
        streams=[_stream("not json"), _stream(json.dumps(PASS_REPORT))]
    )
    judge = Judge(provider, config=_judge_config(retries=2), workspace=tmp_path)
    result = await judge.evaluate(_bundle())
    assert result.attempts == 2
    assert result.report.passed is True


async def test_judge_fails_closed_on_malformed(tmp_path: Path) -> None:
    provider = FakeProvider(streams=[_stream("garbage"), _stream("still garbage")])
    judge = Judge(provider, config=_judge_config(retries=1), workspace=tmp_path)
    result = await judge.evaluate(_bundle())
    assert result.error is not None
    assert result.report.passed is False  # fail closed
    assert result.report.confidence == "low"


async def test_judge_runs_deterministic_check_and_folds_result(tmp_path: Path) -> None:
    async def fake_runner(workspace: Path, output_dir: Path | None) -> PytestResult:
        return PytestResult(ran=True, ok=True, exit_code=0, output="2 passed")

    provider = FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))])
    judge = Judge(
        provider,
        config=_judge_config(pytest_enabled=True),
        workspace=tmp_path,
        test_runner=fake_runner,
    )
    bundle = _bundle()
    result = await judge.evaluate(bundle)
    assert result.report.passed is True
    # Deterministic pytest result was folded into the evidence before prompting.
    assert "pytest PASSED" in bundle.deterministic_results
    assert "2 passed" in bundle.deterministic_results


async def test_judge_skips_deterministic_when_pytest_disabled(tmp_path: Path) -> None:
    async def fail_runner(workspace: Path, output_dir: Path | None) -> PytestResult:
        raise AssertionError("should not be called when pytest disabled")

    provider = FakeProvider(streams=[_stream(json.dumps(PASS_REPORT))])
    judge = Judge(
        provider,
        config=_judge_config(pytest_enabled=False),
        workspace=tmp_path,
        test_runner=fail_runner,
    )
    bundle = _bundle()
    result = await judge.evaluate(bundle)
    assert result.report.passed is True
    assert bundle.deterministic_results == ""


async def test_judge_reports_schema_roundtrip() -> None:
    report = JudgeReport.model_validate(PASS_REPORT)
    assert report.passed is True
    dumped = report.model_dump(mode="json")
    assert dumped["status"] == "pass"


# ---- pytest runner (real subprocess) ----

async def test_pytest_runner_on_passing_test(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n")
    result = await run_pytest(tmp_path, output_dir=tmp_path / "out")
    assert result.ran is True
    assert result.ok is True
    assert result.exit_code == 0
    assert (tmp_path / "out" / "pytest.txt").is_file()


async def test_pytest_runner_on_failing_test(tmp_path: Path) -> None:
    (tmp_path / "test_bad.py").write_text("def test_bad():\n    assert False\n")
    result = await run_pytest(tmp_path)
    assert result.ran is True
    assert result.ok is False
