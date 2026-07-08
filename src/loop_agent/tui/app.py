"""The four-quadrant Textual application.

Layout:
    +---------------------+---------------------+
    | Goal (Q1)           | Goal Evaluator (Q2) |
    +---------------------+---------------------+
    | Agent (Q3)          | Judge (Q4)          |
    +---------------------+---------------------+
    | status bar (run id, workspace, iteration, judge, phase)          |
    | goal input line                                                  |

The app subscribes to the orchestrator's event bus and reflects every
:class:`RunEvent` into the relevant quadrant and the status bar. Run control
(pause/resume/cancel/restart/approve/reject/manual-judge) is driven by
keybindings.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid
from textual.widgets import Footer, Header, Input, Static

from loop_agent.core.config import AppConfig
from loop_agent.core.events import EventBus, Quadrant, RunEvent, Stage
from loop_agent.core.orchestrator import Orchestrator
from loop_agent.core.persistence import RunPaths, create_run
from loop_agent.core.run_state import QuadrantStatus
from loop_agent.core.workspace import resolve_workspace
from loop_agent.goal.schema import GoalSpec
from loop_agent.integrations.telegram import TelegramNotifier
from loop_agent.integrations.telegram_listener import (
    TelegramInputHandlers,
    TelegramListener,
    TelegramMessage,
    send_telegram_message,
)
from loop_agent.tui.help import HelpScreen
from loop_agent.tui.keybindings import bindings_as_tuples
from loop_agent.tui.quadrants import QuadrantPanel
from loop_agent.vendor.deltaflow_ai.provider import ModelProvider

_STAGE_STATUS: dict[Stage, tuple[str, QuadrantStatus]] = {
    Stage.EVALUATION_STARTED: ("goal_evaluator", QuadrantStatus.RUNNING),
    Stage.EVALUATION_COMPLETED: ("goal_evaluator", QuadrantStatus.PASSED),
    Stage.REQUIRES_CLARIFICATION: ("goal_evaluator", QuadrantStatus.WAITING),
    Stage.GOAL_APPROVED: ("goal", QuadrantStatus.PASSED),
    Stage.GOAL_REJECTED: ("goal", QuadrantStatus.CANCELLED),
    Stage.AGENT_STARTED: ("agent", QuadrantStatus.RUNNING),
    Stage.AGENT_CHECKPOINT: ("agent", QuadrantStatus.RUNNING),
    Stage.AGENT_COMPLETED: ("agent", QuadrantStatus.PASSED),
    Stage.JUDGE_STARTED: ("judge", QuadrantStatus.RUNNING),
    Stage.JUDGE_PASSED: ("judge", QuadrantStatus.PASSED),
    Stage.JUDGE_FAILED: ("judge", QuadrantStatus.FAILED),
    Stage.RETRY_STARTED: ("agent", QuadrantStatus.WAITING),
}

_FOCUS_ORDER = ("log-goal", "log-goal_evaluator", "log-agent", "log-judge", "goal-input")


class LoopAgentApp(App[None]):
    """Four-quadrant TUI for goal execution, agent orchestration, and judging."""

    CSS = """
    Screen { layout: vertical; }
    #quadrants { layout: grid; grid-size: 2 2; grid-gutter: 1; height: 1fr; }
    QuadrantPanel { border: round $primary; height: 100%; }
    QuadrantPanel:focus-within { border: heavy $accent; }
    QuadrantPanel:focus-within Label { background: $accent 20%; }
    QuadrantPanel Label { padding: 0 1; }
    RichLog { height: 1fr; }
    #status-bar { height: auto; padding: 0 1; background: $panel; color: $text; }
    #goal-input { dock: bottom; }
    #goal-input:focus { border: heavy $accent; }
    """

    BINDINGS = [
        Binding(key, action, description)
        for key, action, description in bindings_as_tuples()
    ]

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        workspace: Path | None = None,
        providers: dict[str, ModelProvider] | None = None,
        env: dict[str, str] | None = None,
        auto_approve: bool = True,
        config_path: str | None = None,
        resume_run_id: str | None = None,
    ) -> None:
        super().__init__()
        if config is None and env is None:
            from loop_agent.core.config import load_dotenv

            load_dotenv()
        self._config = config or AppConfig.load(config_path, env=env)
        self._env = env
        self._providers = providers or {}
        self._auto_approve = auto_approve
        self._resume_run_id = resume_run_id
        self._bus = EventBus()
        self._orch: Orchestrator | None = None
        self._paths: RunPaths | None = None
        self._focus_index = 0
        self._logs_visible = True
        self._paused = False

        # Project directory support.
        from loop_agent.core.projects import (
            load_active_project,
            resolve_projects_dir,
        )

        self._projects_dir = resolve_projects_dir(
            self._config.agent.workspace.projects_dir
        )
        # Create the projects_dir if configured and doesn't exist yet.
        if self._projects_dir:
            self._projects_dir.mkdir(parents=True, exist_ok=True)
        self._active_project: str | None = None
        # Resolve workspace: explicit > active project > config > CWD.
        if workspace:
            self._workspace = workspace
        elif self._projects_dir:
            active = load_active_project(self._config.runs_dir)
            if active:
                project_path = self._projects_dir / active
                if project_path.is_dir():
                    self._workspace = project_path
                    self._active_project = active
                else:
                    self._workspace = resolve_workspace(self._config.agent.workspace)
            else:
                self._workspace = resolve_workspace(self._config.agent.workspace)
        else:
            self._workspace = resolve_workspace(self._config.agent.workspace)
        self._approval_future: asyncio.Future[bool] | None = None
        self._clarification_future: asyncio.Future[str | None] | None = None
        self._awaiting_clarification = False
        self._input_mode = "goal"  # "goal" | "agent"
        # Thread-safe queues for cross-thread communication (Textual workers run
        # on a separate thread from the main event loop).
        self._clarification_queue: asyncio.Queue[str] = asyncio.Queue()
        self._approval_queue: asyncio.Queue[bool] = asyncio.Queue()
        self._telegram_listener: TelegramListener | None = None

    # ----- composition -----

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Grid(id="quadrants"):
            yield QuadrantPanel("Goal", panel_id="goal")
            yield QuadrantPanel("Goal Evaluator", panel_id="goal_evaluator")
            yield QuadrantPanel("Agent", panel_id="agent")
            yield QuadrantPanel("Judge", panel_id="judge")
        yield Static(self._status_text(), id="status-bar")
        yield Input(placeholder="Enter a goal and press Enter (or Ctrl+S)...", id="goal-input")
        yield Footer()

    def on_mount(self) -> None:
        self._bus.subscribe(self._on_event)
        self._panel("goal").write_line(f"Workspace: {self._workspace}")
        self.query_one("#goal-input", Input).focus()
        # Start Telegram listener immediately (validation happens in background
        # but listener starts regardless if config looks valid).
        self._start_telegram_if_configured()
        # Then handle resume or await a new goal.
        if self._resume_run_id:
            self._start_resume(self._resume_run_id)
        else:
            self._try_auto_resume()

    def _start_telegram_if_configured(self) -> None:
        """Start the Telegram listener if credentials are present (non-blocking)."""
        config = self._config.telegram
        if not config.enabled:
            self._panel("goal").write_line(
                "[dim]Telegram disabled (set TELEGRAM_ENABLED=true to enable).[/dim]"
            )
            return
        token = config.bot_token(self._env)
        chat_id = config.chat_id(self._env)
        if not token or not chat_id:
            self._panel("goal").write_line(
                f"[yellow]Telegram not configured: "
                f"{'missing token' if not token else 'missing chat_id'}[/yellow]"
            )
            return
        # Credentials present — start the listener and send validation in background.
        self._start_telegram_listener()
        self.run_worker(self._validate_telegram(), exclusive=False, group="telegram")

    async def _validate_telegram(self) -> None:
        """Send a startup validation message to confirm Telegram is live."""
        notifier = TelegramNotifier(self._config.telegram, env=self._env)
        record = await notifier.validate()
        if record.sent:
            self._safe_call(
                self._panel("goal").write_line,
                "[green]Telegram OK[/green] — startup message sent. "
                "Bidirectional: reply from Telegram to interact.",
            )
        elif record.error:
            self._safe_call(
                self._panel("goal").write_line,
                f"[red]Telegram send failed: {record.error}[/red]",
            )

    def _safe_call(self, fn: Callable[..., object], *args: object) -> None:
        """Call fn on the Textual main thread if we're in a worker, else directly."""
        import threading  # noqa: PLC0415

        if threading.current_thread() is not threading.main_thread():
            with suppress(Exception):
                self.call_from_thread(fn, *args)
        else:
            with suppress(Exception):
                fn(*args)

    def _do_start_telegram_listener(self) -> None:
        """Actually start the listener (must be called on the Textual main thread)."""
        self._start_telegram_listener()

    def _start_telegram_listener(self) -> None:
        """Start the Telegram polling listener for incoming messages."""
        # Diagnostic breadcrumb.
        from pathlib import Path as _P

        _P("telegram_listener.log").write_text(
            "listener_start called\n"
            f"enabled={self._config.telegram.enabled}\n"
            f"token_present={self._config.telegram.bot_token(self._env) is not None}\n"
            f"chat_id={self._config.telegram.chat_id(self._env)}\n"
        )
        handlers = TelegramInputHandlers(
            on_message=self._on_telegram_message,
            on_command=self._on_telegram_command,
        )
        self._telegram_listener = TelegramListener(
            self._config.telegram,
            handlers=handlers,
            env=self._env,
        )
        self._telegram_listener.start()
        self._panel("goal").write_line(
            "[dim]Telegram listener started (reply to control the agent).[/dim]"
        )

    async def _on_telegram_message(self, msg: TelegramMessage) -> None:
        """Handle an incoming Telegram text message — route like TUI input."""
        text = msg.text.strip()
        if not text:
            return

        # During clarification: answer the question.
        if self._awaiting_clarification:
            self._clarification_queue.put_nowait(text)
            self._tui_write("goal_evaluator", f"[cyan]TG ({msg.from_user}):[/cyan] {text}")
            return

        # During agent execution: steer the agent.
        if self._input_mode == "agent" and self._orch is not None:
            if self._orch.queue_agent_message(text):
                self._tui_write("agent", f"[cyan]TG → agent ({msg.from_user}):[/cyan] {text}")
            return

        # After completion: treat as a follow-up task.
        if self._input_mode == "continue" and self._orch is not None:
            self._tui_write("goal", f"[b]TG follow-up ({msg.from_user}):[/b] {text}")
            self._schedule_continue(text)
            return

        # Otherwise: treat as a new goal.
        if self._orch is None or self._orch.state.phase.value in (
            "idle", "passed", "failed", "cancelled", "errored",
        ):
            self._tui_write("goal", f"[b]TG goal ({msg.from_user}):[/b] {text}")
            self._schedule_goal(text)
        else:
            await self._send_telegram_reply(
                "Run is active. Send /status, /pause, or /cancel."
            )

    async def _on_telegram_command(self, command: str, msg: TelegramMessage) -> None:
        """Handle a Telegram / command — replies immediately from listener thread."""
        if command == "status":
            # /status = project run logs (events.jsonl for the current run).
            await self._handle_status_command_telegram(msg.text)
        elif command == "log":
            # /log = loop-agent app-level logs (telegram_listener.log, diagnostics).
            await self._handle_app_log_command_telegram(msg.text)
        elif command == "pause":
            self._schedule_action(self.action_pause_run)
            await self._send_telegram_reply("Run paused.")
        elif command == "resume":
            self._schedule_action(self.action_resume_run)
            await self._send_telegram_reply("Run resumed.")
        elif command == "cancel":
            self._schedule_action(self.action_cancel_run)
            await self._send_telegram_reply("Cancellation requested.")
        elif command == "help":
            await self._send_telegram_reply(
                "Commands:\n"
                "/status [N] — last N project run events (default 10)\n"
                "/log [N] — last N app-level log lines (default 10)\n"
                "/pause /resume /cancel — run control\n"
                "/clear — reset all state and start fresh\n"
                "/project — show active project\n"
                "/project create <name> — create & switch\n"
                "/project list — list projects\n"
                "/project switch <name> — switch project\n"
                "/help — this message\n\n"
                "Text messages: answer clarifications, steer the agent, "
                "or submit goals/follow-ups."
            )
        elif command.startswith("project"):
            await self._handle_telegram_project(msg.text)
        elif command == "clear":
            self._schedule_action(self._handle_clear_command)
            await self._send_telegram_reply("Cleared. Ready for a new goal.")
        else:
            await self._send_telegram_reply(f"Unknown command: /{command}. Try /help.")

    async def _handle_telegram_project(self, full_text: str) -> None:
        """Handle /project commands from Telegram with reply."""
        from loop_agent.core.projects import (
            create_project,
            get_project,
            list_projects,
            save_active_project,
        )

        parts = full_text.strip().split()
        subcommand = parts[1].lower() if len(parts) > 1 else ""
        arg = " ".join(parts[2:]) if len(parts) > 2 else ""

        if not self._projects_dir:
            await self._send_telegram_reply(
                "No projects_dir configured. Add agent.workspace.projects_dir to config."
            )
            return

        if subcommand == "create" and arg:
            project = create_project(self._projects_dir, arg)
            save_active_project(self._config.runs_dir, project.name)
            self._switch_to_project(project.name, project.path)
            self._tui_write("goal", f"[green]Created project '{project.name}'[/green]")
            await self._send_telegram_reply(f"✓ Created project '{project.name}' at {project.path}")
        elif subcommand == "list":
            projects = list_projects(self._projects_dir)
            if not projects:
                await self._send_telegram_reply("No projects yet. Use /project create <name>")
            else:
                await self._send_project_list_paginated(projects)
        elif subcommand == "switch" and arg:
            found = get_project(self._projects_dir, arg)
            if found is None:
                await self._send_telegram_reply(
                    f"Project '{arg}' not found. Use /project list or /project create {arg}"
                )
            else:
                save_active_project(self._config.runs_dir, found.name)
                self._switch_to_project(found.name, found.path)
                self._tui_write("goal", f"[green]Switched to '{found.name}'[/green]")
                await self._send_telegram_reply(f"✓ Switched to project '{found.name}'")
        elif not subcommand or subcommand == "status":
            if self._active_project:
                await self._send_telegram_reply(
                    f"Active project: {self._active_project}\nPath: {self._workspace}"
                )
            projects = list_projects(self._projects_dir)
            if projects:
                await self._send_project_list_paginated(projects)
            elif not self._active_project:
                await self._send_telegram_reply("No projects yet. Use /project create <name>")
        else:
            await self._send_telegram_reply(
                "Usage: /project create <name> | /project list | /project switch <name>"
            )

    async def _send_project_list_paginated(self, projects: list[object]) -> None:
        """Send the project list as paginated Telegram messages (~50 per page)."""
        import asyncio as _asyncio  # noqa: PLC0415

        page_size = 50
        total = len(projects)
        pages = (total + page_size - 1) // page_size

        for page_num in range(pages):
            start = page_num * page_size
            end = min(start + page_size, total)
            chunk = projects[start:end]
            header = f"Projects ({total} total) — page {page_num + 1}/{pages}:"
            lines = [header]
            for p in chunk:
                marker = " ← active" if getattr(p, "name", "") == self._active_project else ""
                lines.append(f"  {getattr(p, 'name', '?')}{marker}")
            await self._send_telegram_reply("\n".join(lines))
            if page_num < pages - 1:
                await _asyncio.sleep(0.3)  # brief pause between pages

    async def _send_paginated_text(self, text: str, *, max_len: int = 4000) -> None:
        """Split *text* into pages that fit within Telegram's message limit and send each."""
        import asyncio as _asyncio  # noqa: PLC0415

        if len(text) <= max_len:
            await self._send_telegram_reply(text)
            return

        # Split on line boundaries so we don't cut mid-line.
        lines = text.split("\n")
        page: list[str] = []
        page_len = 0
        page_num = 0

        for line in lines:
            # +1 accounts for the newline separator between lines.
            added_len = len(line) + (1 if page else 0)
            if page and page_len + added_len > max_len:
                await self._send_telegram_reply("\n".join(page))
                page_num += 1
                await _asyncio.sleep(0.3)
                page = []
                page_len = 0
            page.append(line)
            page_len += added_len

        if page:
            await self._send_telegram_reply("\n".join(page))

    def _tui_write(self, panel: str, text: str) -> None:
        """Thread-safe, non-blocking write to a TUI panel."""
        with suppress(Exception):
            self.call_from_thread(self._panel(panel).write_line, text)

    def _schedule_action(self, action: Callable[[], None]) -> None:
        """Schedule a sync action on the Textual main thread (non-blocking)."""
        with suppress(Exception):
            self.call_from_thread(action)

    def _schedule_goal(self, text: str) -> None:
        """Schedule a new goal run on the Textual main thread."""
        with suppress(Exception):
            self.call_from_thread(self.run_worker, self.run_goal(text), exclusive=True)

    def _schedule_continue(self, text: str) -> None:
        """Schedule a follow-up continuation on the Textual main thread."""
        with suppress(Exception):
            self.call_from_thread(
                self.run_worker, self._continue_goal(text), exclusive=True
            )

    async def _send_telegram_reply(self, text: str) -> None:
        """Send a reply back to the configured Telegram chat."""
        await send_telegram_message(self._config.telegram, text, env=self._env)

    def _start_resume(self, run_id: str) -> None:
        from loop_agent.core.resume import load_resume

        info = load_resume(self._config.runs_dir, run_id)
        if info is None or not info.goal_text:
            self._panel("goal").write_line(f"[red]Cannot resume run {run_id}[/red]")
            return
        self._panel("goal").write_line(f"[b]Resuming run {run_id}[/b]: {info.goal_text}")
        self.run_worker(
            self.run_goal(info.goal_text, resume_run_id=run_id), exclusive=True
        )

    def _try_auto_resume(self) -> None:
        """Auto-resume the latest run if one exists and matches the current workspace."""
        from loop_agent.core.resume import list_run_summaries, load_resume

        summaries = list_run_summaries(self._config.runs_dir)
        if not summaries:
            self._panel("goal").write_line("Type a free-text goal below and submit.")
            return
        # Check the latest run — only resume if it's actually resumable and its
        # workspace matches ours.
        latest = summaries[-1]
        if not latest.resumable:
            self._panel("goal").write_line(
                f"[dim]Last run ({latest.run_id}) already {latest.phase}.[/dim]"
            )
            self._panel("goal").write_line("Type a free-text goal below and submit.")
            return
        if latest.goal:
            info = load_resume(self._config.runs_dir, latest.run_id)
            if info and info.state:
                saved_ws = info.state.workspace
                current_ws = str(self._workspace)
                if saved_ws and saved_ws != current_ws:
                    self._panel("goal").write_line(
                        f"[dim]Last run was for a different workspace "
                        f"({saved_ws}), not resuming.[/dim]"
                    )
                    self._panel("goal").write_line(
                        "Type a free-text goal below and submit."
                    )
                    return
            self._panel("goal").write_line(
                f"[yellow]Loading run {latest.run_id} ({latest.phase})[/yellow]"
            )
            self._panel("goal").write_line(f"[b]Goal:[/b] {latest.goal}")
            self._start_resume(latest.run_id)
        else:
            self._panel("goal").write_line("Type a free-text goal below and submit.")

    # ----- helpers -----

    def _panel(self, quadrant: str) -> QuadrantPanel:
        return self.query_one(f"#panel-{quadrant}", QuadrantPanel)

    def _status_text(self) -> str:
        run_id = self._paths.run_id if self._paths else "-"
        iteration = self._orch.state.iteration if self._orch else 0
        judge = self._orch.state.quadrant_status["judge"].value if self._orch else "idle"
        phase = self._orch.state.phase.value if self._orch else "idle"
        paused = " [PAUSED]" if self._paused else ""
        project = f"  project:{self._active_project}" if self._active_project else ""
        return (
            f"run:{run_id}  ws:{self._workspace}  iter:{iteration}  "
            f"judge:{judge}  phase:{phase}{paused}{project}"
        )

    def _refresh_status(self) -> None:
        self.query_one("#status-bar", Static).update(self._status_text())

    async def _on_event(self, event: RunEvent) -> None:
        # Route to the relevant quadrant, if any.
        mapping = _STAGE_STATUS.get(event.stage)
        if mapping is not None:
            quadrant, status = mapping
            panel = self._panel(quadrant)
            panel.set_status(status)
            if event.message:
                panel.write_line(event.message)
        elif event.quadrant != Quadrant.SYSTEM:
            self._panel(event.quadrant.value).write_line(event.message)
        else:
            # System messages: surface on all panels' relevance is noisy; log to
            # the agent panel and the status bar.
            if event.message:
                self._panel("agent").write_line(f"[dim]system:[/dim] {event.message}")

        if event.stage == Stage.REQUIRES_CLARIFICATION:
            self._awaiting_clarification = True
            self._panel("goal").set_status(QuadrantStatus.WAITING)
            self._panel("goal").write_line("Clarification needed — type an answer and submit.")
        elif event.stage == Stage.AGENT_STARTED and self._input_mode != "agent":
            # Goal is set + evaluated; move the chat bar to the agent so ad-hoc
            # comments / status requests can be sent to the running agent.
            self._set_input_mode("agent")
            self._panel("agent").write_line(
                "[cyan]Chat is now attached to the Agent — type a comment or "
                "'status' and submit to message it.[/cyan]"
            )
            with suppress(Exception):
                self.query_one("#goal-input", Input).focus()
        elif event.stage in (
            Stage.FINAL_SUCCESS,
            Stage.FINAL_FAILURE,
            Stage.RUN_CANCELLED,
        ):
            self._set_input_mode("continue")
        self._refresh_status()

    def _set_input_mode(self, mode: str) -> None:
        self._input_mode = mode
        input_widget = self.query_one("#goal-input", Input)
        if mode == "agent":
            input_widget.placeholder = "Message the agent (e.g. 'status') and press Enter..."
        elif mode == "continue":
            input_widget.placeholder = (
                "Add a follow-up task (same goal/workspace) or type a new goal..."
            )
        else:
            input_widget.placeholder = "Enter a goal and press Enter (or Ctrl+S)..."

    # ----- run lifecycle -----

    async def run_goal(self, goal_text: str, *, resume_run_id: str | None = None) -> None:
        """Create (or reopen) a run and execute the orchestrator loop."""
        # Tear down the previous orchestrator's bus subscriptions to prevent
        # duplicate event delivery (e.g. duplicated Telegram notifications).
        if self._orch is not None:
            self._orch.teardown()

        start_iteration = 0
        resume_state = None
        if resume_run_id is not None:
            from loop_agent.core.resume import load_resume

            info = load_resume(self._config.runs_dir, resume_run_id)
            if info is not None:
                self._paths = info.paths
                start_iteration = info.next_iteration
                resume_state = info.state
            else:
                self._paths = create_run(self._config.runs_dir)
        else:
            self._paths = create_run(self._config.runs_dir)
        notifier = TelegramNotifier(self._config.telegram, paths=self._paths, env=self._env)
        self._orch = Orchestrator(
            self._config,
            workspace=self._workspace,
            paths=self._paths,
            bus=self._bus,
            notifier=notifier,
            env=self._env,
            goal_evaluator_provider=self._providers.get("goal_evaluator"),
            agent_provider=self._providers.get("agent"),
            judge_provider=self._providers.get("judge"),
            auto_approve=self._auto_approve,
            approval_gate=None if self._auto_approve else self._approval_gate,
            clarification_gate=self._clarification_gate,
            start_iteration=start_iteration,
            resume_state=resume_state,
        )
        self._refresh_status()
        await self._orch.execute(goal_text)
        self._refresh_status()
        # Ensure the input mode reflects the final state.
        if self._orch.state.phase.value in ("passed", "failed"):
            self._set_input_mode("continue")
        elif self._orch.state.phase.value in ("cancelled", "errored"):
            self._set_input_mode("goal")

    async def _continue_goal(self, additional_task: str) -> None:
        """Continue the completed run with a follow-up task (same goal/run)."""
        if self._orch is None:
            return
        self._refresh_status()
        await self._orch.continue_goal(additional_task)
        self._refresh_status()

    async def _approval_gate(self, spec: GoalSpec) -> bool:
        self._panel("goal").write_line("Awaiting approval: Ctrl+A approve / Ctrl+J reject")
        # Drain any stale items.
        while not self._approval_queue.empty():
            try:
                self._approval_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        return await self._approval_queue.get()

    async def _clarification_gate(self, spec: GoalSpec) -> str | None:
        # Drain any stale items.
        while not self._clarification_queue.empty():
            try:
                self._clarification_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._awaiting_clarification = True
        answer = await self._clarification_queue.get()
        self._awaiting_clarification = False
        return answer or None

    # ----- input -----

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        # Handle /log command (app-level logs).
        if text.startswith("/log"):
            self._handle_app_log_command(text)
            return
        # Handle /status command (project run events).
        if text.startswith("/status"):
            self._handle_status_command(text)
            return
        # Handle /project commands from the TUI input.
        if text.startswith("/project"):
            self._handle_project_command(text)
            return
        # Handle /clear command — reset all internal state for a fresh start.
        if text.startswith("/clear"):
            self._handle_clear_command()
            return
        if self._awaiting_clarification:
            self._panel("goal_evaluator").write_line(f"[cyan]Answer:[/cyan] {text}")
            self._clarification_queue.put_nowait(text)
            return
        if self._input_mode == "agent" and self._orch is not None:
            if self._orch.queue_agent_message(text):
                self._panel("agent").write_line(f"[cyan]you → agent:[/cyan] {text}")
            else:
                self._panel("agent").write_line("[dim]Agent is not active right now.[/dim]")
            return
        if self._input_mode == "continue" and self._orch is not None:
            # Continue the same run with a follow-up task.
            self._panel("goal").write_line(f"[b]Follow-up:[/b] {text}")
            self.run_worker(self._continue_goal(text), exclusive=True)
            return
        if self._orch is not None and self._orch.state.phase.value not in (
            "idle",
            "passed",
            "failed",
            "cancelled",
            "errored",
        ):
            self._panel("goal").write_line("A run is already active.")
            return
        self._panel("goal").write_line(f"[b]Goal:[/b] {text}")
        self.run_worker(self.run_goal(text), exclusive=True)

    # ----- actions (keybindings) -----

    def action_cycle_focus(self) -> None:
        self._focus_index = (self._focus_index + 1) % len(_FOCUS_ORDER)
        target = _FOCUS_ORDER[self._focus_index]
        with suppress(Exception):  # focus best-effort
            self.query_one(f"#{target}").focus()

    def action_submit_goal(self) -> None:
        input_widget = self.query_one("#goal-input", Input)
        self.on_input_submitted(Input.Submitted(input_widget, input_widget.value))

    def action_pause_run(self) -> None:
        if self._orch is not None:
            self._orch.pause()
            self._paused = True
            self._refresh_status()

    def action_resume_run(self) -> None:
        if self._orch is not None:
            self._orch.resume()
            self._paused = False
            self._refresh_status()

    def action_cancel_run(self) -> None:
        if self._orch is not None:
            self._orch.cancel()
            self._panel("agent").write_line("[red]Cancellation requested[/red]")

    def action_restart_run(self) -> None:
        goal = self._orch.state.original_goal if self._orch else ""
        if goal:
            self._panel("goal").write_line("Restarting run...")
            self.run_worker(self.run_goal(goal), exclusive=True)

    def action_approve_goal(self) -> None:
        self._approval_queue.put_nowait(True)
        self._panel("goal").write_line("[green]Approved[/green]")

    def action_reject_goal(self) -> None:
        self._approval_queue.put_nowait(False)
        self._panel("goal").write_line("[red]Rejected[/red]")

    def action_manual_judge(self) -> None:
        self._panel("judge").write_line(
            "Manual judge runs automatically after each agent attempt in this build."
        )

    def action_toggle_logs(self) -> None:
        self._logs_visible = not self._logs_visible
        display = "block" if self._logs_visible else "none"
        for quadrant in ("goal", "goal_evaluator", "agent", "judge"):
            self._panel(quadrant).log_widget.styles.display = display

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def on_unmount(self) -> None:
        """Clean up the Telegram listener on exit."""
        if self._telegram_listener is not None:
            self._telegram_listener.stop()

    # ----- project commands -----
    # ----- log/status commands -----

    def _handle_status_command(self, text: str) -> None:
        """Show the last N lines from the current run's events.jsonl."""
        parts = text.strip().split()
        try:
            n = int(parts[1]) if len(parts) > 1 else 10
        except ValueError:
            n = 10
        n = max(1, min(n, 200))

        if self._paths is None:
            self._panel("agent").write_line("[dim]No active run — no logs to show.[/dim]")
            return

        events_file = self._paths.events_jsonl
        if not events_file.is_file():
            self._panel("agent").write_line("[dim]No events.jsonl yet.[/dim]")
            return

        lines = events_file.read_text(encoding="utf-8").splitlines()
        tail = lines[-n:]
        self._panel("agent").write_line(f"[dim]--- last {len(tail)} log entries ---[/dim]")
        for line in tail:
            # Parse the JSON to show a human-readable summary.
            import json  # noqa: PLC0415

            try:
                entry = json.loads(line)
                stage = entry.get("stage", "?")
                msg = entry.get("message", "")
                ts = entry.get("timestamp", "")[:19]
                quadrant = entry.get("quadrant", "")
                display = f"[dim]{ts}[/dim] [{quadrant}] {stage}: {msg[:120]}"
            except (json.JSONDecodeError, KeyError):
                display = line[:150]
            self._panel("agent").write_line(display)

    def _handle_app_log_command(self, text: str) -> None:
        """Show the last N lines from the app log (telegram_listener.log)."""
        parts = text.strip().split()
        try:
            n = int(parts[1]) if len(parts) > 1 else 10
        except ValueError:
            n = 10
        n = max(1, min(n, 100))

        from pathlib import Path as _P  # noqa: PLC0415

        log_file = _P("telegram_listener.log")
        if not log_file.is_file():
            self._panel("agent").write_line("[dim]No app log file found.[/dim]")
            return

        lines = log_file.read_text(encoding="utf-8").splitlines()
        tail = lines[-n:]
        self._panel("agent").write_line(f"[dim]--- app log (last {len(tail)} lines) ---[/dim]")
        for line in tail:
            self._panel("agent").write_line(f"[dim]{line}[/dim]")

    async def _handle_status_command_telegram(self, text: str) -> None:
        """Handle /status from Telegram — reply with last N run events."""
        parts = text.strip().split()
        try:
            n = int(parts[1]) if len(parts) > 1 else 10
        except ValueError:
            n = 10
        n = max(1, min(n, 50))  # cap at 50 for Telegram message limits

        if self._paths is None:
            await self._send_telegram_reply("No active run — no logs.")
            return

        events_file = self._paths.events_jsonl
        if not events_file.is_file():
            await self._send_telegram_reply("No events.jsonl yet.")
            return

        import json  # noqa: PLC0415

        lines = events_file.read_text(encoding="utf-8").splitlines()
        tail = lines[-n:]
        output_lines = []
        for line in tail:
            try:
                entry = json.loads(line)
                stage = entry.get("stage", "?")
                msg = entry.get("message", "")[:80]
                quadrant = entry.get("quadrant", "")
                output_lines.append(f"[{quadrant}] {stage}: {msg}")
            except (json.JSONDecodeError, KeyError):
                output_lines.append(line[:80])
        reply = f"Last {len(tail)} log entries:\n\n" + "\n".join(output_lines)
        await self._send_paginated_text(reply)

    async def _handle_app_log_command_telegram(self, text: str) -> None:
        """Handle /log from Telegram — reply with last N lines of the app log."""
        parts = text.strip().split()
        try:
            n = int(parts[1]) if len(parts) > 1 else 10
        except ValueError:
            n = 10
        n = max(1, min(n, 50))

        from pathlib import Path as _P  # noqa: PLC0415

        log_file = _P("telegram_listener.log")
        if not log_file.is_file():
            await self._send_telegram_reply("No app log file (telegram_listener.log) found.")
            return

        lines = log_file.read_text(encoding="utf-8").splitlines()
        tail = lines[-n:]
        if not tail:
            await self._send_telegram_reply("App log is empty.")
            return

        header = f"App log (last {len(tail)} lines):\n\n"
        body = "\n".join(tail)
        await self._send_paginated_text(header + body)


    def _handle_project_command(self, text: str) -> None:
        """Handle /project commands from TUI input or Telegram."""
        from loop_agent.core.projects import (
            create_project,
            get_project,
            list_projects,
            save_active_project,
        )

        parts = text.strip().split()
        subcommand = parts[1].lower() if len(parts) > 1 else ""
        arg = " ".join(parts[2:]) if len(parts) > 2 else ""

        if not self._projects_dir:
            self._panel("goal").write_line(
                "[yellow]No projects_dir configured. Add "
                "agent.workspace.projects_dir to your config.[/yellow]"
            )
            return

        if subcommand == "create" and arg:
            project = create_project(self._projects_dir, arg)
            save_active_project(self._config.runs_dir, project.name)
            self._switch_to_project(project.name, project.path)
            self._panel("goal").write_line(
                f"[green]Created project '{project.name}' at {project.path}[/green]"
            )
        elif subcommand == "list":
            projects = list_projects(self._projects_dir)
            if not projects:
                self._panel("goal").write_line(
                    "[dim]No projects yet. Use /project create <name>[/dim]"
                )
            else:
                lines = ["[b]Projects:[/b]"]
                for p in projects:
                    marker = " ← active" if p.name == self._active_project else ""
                    lines.append(f"  {p.name} ({p.file_count} files){marker}")
                self._panel("goal").write_line("\n".join(lines))
        elif subcommand == "switch" and arg:
            found = get_project(self._projects_dir, arg)
            if found is None:
                self._panel("goal").write_line(
                    f"[red]Project '{arg}' not found. "
                    f"Use /project list or /project create {arg}[/red]"
                )
            else:
                save_active_project(self._config.runs_dir, found.name)
                self._switch_to_project(found.name, found.path)
                self._panel("goal").write_line(
                    f"[green]Switched to project '{found.name}'[/green]"
                )
        elif not subcommand or subcommand == "status":
            # Show both active project and list.
            if self._active_project:
                self._panel("goal").write_line(
                    f"Active project: [b]{self._active_project}[/b] ({self._workspace})"
                )
            projects = list_projects(self._projects_dir)
            if projects:
                lines = ["[b]Projects:[/b]"]
                for p in projects:
                    marker = " ← active" if p.name == self._active_project else ""
                    lines.append(f"  {p.name} ({p.file_count} files){marker}")
                self._panel("goal").write_line("\n".join(lines))
            elif not self._active_project:
                self._panel("goal").write_line(
                    "[dim]No projects yet. Use /project create <name>[/dim]"
                )
        else:
            self._panel("goal").write_line(
                "Usage: /project create <name> | /project list | "
                "/project switch <name> | /project"
            )

    def _switch_to_project(self, name: str, path: Path) -> None:
        """Switch the active workspace to a project directory."""
        self._active_project = name
        self._workspace = path
        # Reset the orchestrator so the next goal runs in the new workspace.
        self._orch = None
        self._input_mode = "goal"
        self._set_input_mode("goal")
        self._refresh_status()

    def _handle_clear_command(self) -> None:
        """Reset all internal state so the user can start fresh.

        This clears the goal, quadrant logs, run state, orchestrator, and
        workspace/project selection without touching any project files or
        workspace contents.
        """
        # Tear down the current orchestrator cleanly.
        if self._orch is not None:
            self._orch.teardown()
        self._orch = None
        self._paths = None

        # Reset workspace to the default (config or CWD) and clear project.
        self._active_project = None
        self._workspace = resolve_workspace(self._config.agent.workspace)

        # Reset run control flags.
        self._paused = False
        self._awaiting_clarification = False

        # Drain any stale items from clarification/approval queues so they
        # don't leak into the next run.
        while not self._clarification_queue.empty():
            try:
                self._clarification_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        while not self._approval_queue.empty():
            try:
                self._approval_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        # Clear all quadrant panels (logs + status badges).
        for quadrant in ("goal", "goal_evaluator", "agent", "judge"):
            panel = self._panel(quadrant)
            panel.log_widget.clear()
            panel.set_status(QuadrantStatus.IDLE)

        # Reset input mode to goal entry and focus the input.
        self._input_mode = "goal"
        self._set_input_mode("goal")
        self._refresh_status()
        self.query_one("#goal-input", Input).focus()

        # Show a confirmation so the user knows it worked.
        self._panel("goal").write_line(
            f"[green]Cleared.[/green] Workspace: {self._workspace}"
        )
        self._panel("goal").write_line("Type a free-text goal below and submit.")
