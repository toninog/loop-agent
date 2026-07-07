"""Independent Judge: evidence bundle -> validated :class:`JudgeReport`.

The Judge runs on its OWN provider/model and only ever sees an
:class:`EvidenceBundle` (never the agent transcript). It optionally runs
deterministic checks (pytest) first, folds their results into the evidence, then
asks the model for a structured verdict. Malformed output is retried; on total
failure it fails closed (status="fail", low confidence) rather than passing.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from loop_agent.core.completion import complete_text
from loop_agent.core.config import JudgeConfig
from loop_agent.core.events import EventBus, Quadrant, emit_llm_interaction, emit_log
from loop_agent.core.jsonio import extract_json_object
from loop_agent.judge.evidence import EvidenceBundle
from loop_agent.judge.schema import JudgeReport
from loop_agent.judge.system_prompt import JUDGE_SYSTEM_PROMPT, build_judge_user_prompt
from loop_agent.tools.pytest_runner import PytestResult, run_pytest
from loop_agent.vendor.deltaflow_ai.provider import CancellationToken, ModelProvider

# Injectable deterministic test runner (workspace, output_dir) -> PytestResult.
TestRunner = Callable[[Path, Path | None], Awaitable[PytestResult]]


@dataclass(slots=True)
class JudgeEvaluationResult:
    """Outcome of a judge evaluation attempt sequence."""

    report: JudgeReport
    raw_output: str = ""
    attempts: int = 0
    error: str | None = None
    parse_errors: list[str] = field(default_factory=list)


async def _default_test_runner(workspace: Path, output_dir: Path | None) -> PytestResult:
    return await run_pytest(workspace, output_dir=output_dir)


class Judge:
    """Independent LLM + deterministic-tool evaluator."""

    def __init__(
        self,
        provider: ModelProvider,
        *,
        config: JudgeConfig,
        workspace: Path,
        system_prompt: str | None = None,
        test_runner: TestRunner | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self._provider = provider
        self._config = config
        self._workspace = workspace
        self._system = system_prompt or config.system_prompt or JUDGE_SYSTEM_PROMPT
        self._test_runner = test_runner
        self._bus = bus

    async def evaluate(
        self,
        bundle: EvidenceBundle,
        *,
        evaluation_dir: Path | None = None,
        signal: CancellationToken | None = None,
    ) -> JudgeEvaluationResult:
        """Evaluate an evidence bundle and return a validated verdict."""
        bundle = await self._run_deterministic_checks(bundle, evaluation_dir)

        max_attempts = max(1, self._config.limits.max_judge_retries + 1)
        parse_errors: list[str] = []
        last_raw = ""

        for attempt in range(1, max_attempts + 1):
            user = build_judge_user_prompt(bundle)
            completion = await complete_text(
                self._provider,
                model=self._config.model.name,
                system=self._system,
                user=user,
                signal=signal,
            )
            last_raw = completion.text
            await emit_llm_interaction(
                self._bus,
                Quadrant.JUDGE,
                request=user,
                response=completion.text or (completion.error or "(no output)"),
                label=f"judge attempt {attempt}",
            )
            if completion.error is not None:
                parse_errors.append(f"attempt {attempt}: provider error: {completion.error}")
                continue
            report = self._parse(completion.text)
            if report is not None:
                return JudgeEvaluationResult(
                    report=report,
                    raw_output=last_raw,
                    attempts=attempt,
                    parse_errors=parse_errors,
                )
            parse_errors.append(f"attempt {attempt}: could not parse a valid JudgeReport")

        # Fail closed.
        fallback = JudgeReport(
            status="fail",
            summary="Judge could not produce a valid verdict; failing closed.",
            failures=["The judge output could not be parsed into a valid report."],
            required_fixes=["Re-run the judge or inspect the raw judge output."],
            confidence="low",
        )
        return JudgeEvaluationResult(
            report=fallback,
            raw_output=last_raw,
            attempts=max_attempts,
            error="judge failed to produce a valid JudgeReport",
            parse_errors=parse_errors,
        )

    async def _run_deterministic_checks(
        self, bundle: EvidenceBundle, evaluation_dir: Path | None
    ) -> EvidenceBundle:
        if not self._config.tools.pytest:
            return bundle
        runner = self._test_runner or _default_test_runner
        test_dir = (evaluation_dir / "test_results") if evaluation_dir is not None else None
        try:
            result = await runner(self._workspace, test_dir)
        except Exception as exc:  # noqa: BLE001 - deterministic tools must not crash the judge
            bundle.deterministic_results = f"pytest could not run: {exc}"
            return bundle
        if not result.ran:
            bundle.deterministic_results = f"pytest skipped: {result.skipped_reason}"
        else:
            verdict = "PASSED" if result.ok else "FAILED"
            bundle.deterministic_results = (
                f"pytest {verdict} (exit={result.exit_code})\n{result.output[-4000:]}"
            )
        await emit_log(
            self._bus, Quadrant.JUDGE, f"deterministic check:\n{bundle.deterministic_results}"
        )
        return bundle

    def _parse(self, text: str) -> JudgeReport | None:
        payload = extract_json_object(text)
        if payload is None:
            return None
        status = payload.get("status")
        if status not in ("pass", "fail"):
            return None
        try:
            return JudgeReport.model_validate(payload)
        except ValueError:
            return None
