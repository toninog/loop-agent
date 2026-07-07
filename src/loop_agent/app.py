"""Command-line entry point for Loop-Agent."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(
    help="Loop-Agent: four-quadrant TUI for goal execution, agent orchestration, and judging.",
    no_args_is_help=False,
)


@app.command()
def run(
    config: str | None = typer.Option(None, "--config", "-c", help="Path to a YAML config file."),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Workspace directory (defaults to the CWD)."
    ),
    resume: str | None = typer.Option(
        None, "--resume", "-r", help="Resume an interrupted run by run id."
    ),
) -> None:
    """Launch the four-quadrant TUI (optionally resuming a prior run)."""
    from loop_agent.core.config import load_dotenv
    from loop_agent.tui.app import LoopAgentApp

    load_dotenv()  # pick up TELEGRAM_*, OPENAI_API_KEY, etc. from ./.env
    tui = LoopAgentApp(
        config_path=config,
        workspace=Path(workspace) if workspace else None,
        resume_run_id=resume,
    )
    tui.run()


@app.command()
def runs(
    config: str | None = typer.Option(None, "--config", "-c", help="Path to a YAML config file."),
) -> None:
    """List recorded runs and whether they can be resumed."""
    from loop_agent.core.config import AppConfig, load_dotenv
    from loop_agent.core.resume import list_run_summaries

    load_dotenv()
    app_config = AppConfig.load(config)
    summaries = list_run_summaries(app_config.runs_dir)
    if not summaries:
        typer.echo(f"No runs found under {app_config.runs_dir}")
        raise typer.Exit(0)
    for summary in summaries:
        flag = "resumable" if summary.resumable else "done"
        goal = (summary.goal[:60] + "...") if len(summary.goal) > 60 else summary.goal
        typer.echo(
            f"{summary.run_id}  [{summary.phase}/{summary.final_status or '-'}] "
            f"({flag})  {goal}"
        )


def main() -> None:
    """Entry point wrapper."""
    app()


if __name__ == "__main__":
    main()
