# Loop-Agent

A four-quadrant terminal UI (TUI) for **goal execution, agent orchestration, and
independent evaluation**. You type a free-text goal; Loop-Agent normalizes it
into a structured spec, runs an agent to accomplish it in your workspace, then
has an **independent judge** verify the result from evidence only — looping the
judge's feedback back to the agent until it passes or a configured limit is hit.

It is built on a vendored, self-contained copy of the
[`deltaflow`](https://) agent harness (`deltaflow_ai` + `deltaflow_agent`) and
follows loop-engineering patterns (maker/checker split, durable run state,
budgets/limits, path denylist, human gates, kill switch).

```
+-----------------------------+-----------------------------+
| Q1  Goal                    | Q2  Goal Evaluator          |
|  free-text goal in          |  goal -> structured spec    |
+-----------------------------+-----------------------------+
| Q3  Agent                   | Q4  Judge                   |
|  executes in the workspace  |  independent verification   |
+-----------------------------+-----------------------------+
 status: run id · workspace · iteration · judge · phase
 > goal input line
```

## Contents
- [How it works](#how-it-works)
- [Installation](#installation)
- [Configuration](#configuration)
- [Environment variables](#environment-variables)
- [Running the TUI](#running-the-tui)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Quadrant behaviour](#quadrant-behaviour)
- [Loop behaviour and limits](#loop-behaviour-and-limits)
- [Telegram notifications](#telegram-notifications)
- [Run persistence and audit](#run-persistence-and-audit)
- [Safety and tool permissions](#safety-and-tool-permissions)
- [Resuming a run](#resuming-a-run)
- [Inspecting logs](#inspecting-logs)
- [Testing](#testing)
- [Known limitations](#known-limitations)

## How it works

1. You enter a free-text goal (Q1).
2. The **Goal Evaluator** (Q2) turns it into a structured `GoalSpec` — end
   state, evidence-based success criteria, constraints, expected artifacts,
   validation plan, risks. If the goal is too ambiguous it asks you to clarify
   instead of guessing.
3. You approve the spec (or it auto-approves in headless mode).
4. The **Agent** (Q3) works on the goal in the workspace using permission-gated
   tools (shell, file edit, ...), producing artifacts and logs.
5. The **Judge** (Q4) independently evaluates the result. It never sees the
   agent's conversation — only an *evidence bundle* (goal spec, diffs, produced
   files, command outputs, deterministic test results).
6. If the judge **passes**, the run ends successfully. If it **fails**, the
   failure report is injected back into the agent as feedback and the loop
   continues — until success, cancellation, or a configured limit.

## Installation

Requires Python ≥ 3.12. Using [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.12
uv pip install -e .
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Optional heavy tools (browser/UI validation) are **not** required; they degrade
gracefully when absent:

```bash
pip install playwright pillow   # screenshot capture + inspection
python -m playwright install chromium
pip install browser-use         # natural-language browser tasks
```

## Configuration

Configuration is resolved with the precedence **defaults → YAML file → environment
overrides**. Every field has a default, so an empty config still works. Copy the
example and edit:

```bash
cp config.example.yaml loop-agent.yaml
```

Each quadrant (`goal`, `goal_evaluator`, `agent`, `judge`) has its own `model`
(provider, name, `api_key_env`, base URL, temperature, max tokens, timeouts),
plus the `agent`/`judge` quadrants have `tools`, `safety`, and `limits`. See
`config.example.yaml` for the full annotated structure.

Model/provider names are **never hardcoded** — they come from config. API keys
are referenced only by the *name* of the environment variable that holds them
(`api_key_env`), never stored in the config file.

Any value can be overridden from the environment using the
`LOOPAGENT__SECTION__FIELD` convention, e.g.:

```bash
export LOOPAGENT__AGENT__MODEL__NAME=gpt-4o
export LOOPAGENT__AGENT__LIMITS__MAX_ITERATIONS=6
```

## Environment variables

See `.env.example`. A `.env` file in the working directory is **loaded
automatically** on startup (`loop-agent run`/`runs`); real environment variables
take precedence over `.env` values. Key variables:

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Default key for OpenAI-compatible quadrants (`api_key_env`). |
| `ANTHROPIC_API_KEY` | Key for quadrants using `provider: anthropic`. |
| `TELEGRAM_ENABLED` | `true`/`false` to toggle Telegram notifications. |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token (name configurable via `bot_token_env`). |
| `TELEGRAM_CHAT_ID` | Target chat id (name configurable via `chat_id_env`). |
| `LOOP_AGENT_CONFIG` | Path to a YAML config file. |
| `LOOPAGENT__...` | Override any config value (see above). |

## Running the TUI

```bash
loop-agent run                      # launch in the current working directory
loop-agent run --workspace /path    # use another workspace explicitly
loop-agent run --config my.yaml     # use a specific config file
loop-agent run --resume <run-id>    # resume an interrupted run
loop-agent runs                     # list recorded runs (and which are resumable)
```

The system operates in the **current working directory by default**; it only
uses another workspace when you pass `--workspace`. The active workspace is
always shown in the status bar.

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `F6` | Cycle focus through quadrants (and the input line) |
| `Ctrl+S` | Submit the goal (Enter in the input also works) |
| `Ctrl+P` | Pause the run |
| `Ctrl+R` | Resume the run |
| `Ctrl+X` | Cancel the run |
| `Ctrl+N` | Restart the run (same goal) |
| `Ctrl+A` | Approve the goal evaluation |
| `Ctrl+J` | Reject the goal evaluation |
| `Ctrl+G` | Trigger a manual judge run |
| `Ctrl+L` | Toggle logs / details |
| `F1` | Help screen |
| `Ctrl+Q` | Quit |

Press `F1` in the app for the same list plus quadrant/loop notes.

## Quadrant behaviour

Each quadrant shows a title, a status badge (idle / running / waiting / passed /
failed / paused / cancelled / errored), and a scrollable log. Status updates
stream live as the run progresses. **All LLM interactions** (evaluator/judge
prompts and responses, and the agent's assistant messages, thinking, tool calls,
and tool results) stream into the relevant quadrant's log. These verbose logs are
shown in the TUI and persisted to `events.jsonl`, but are kept local (not sent to
Telegram) so notifications stay to lifecycle stages only.

- **Goal (Q1):** accepts and displays the free-text goal and normalized state.
- **Goal Evaluator (Q2):** produces the structured spec; requests clarification
  when the goal is ambiguous (type your answer in the input line and submit).
- **Agent (Q3):** streams tool activity and attempt summaries. Once the goal is
  evaluated and the agent starts, the input line **attaches to the Agent** — type
  an ad-hoc comment or `status` and press Enter to inject it into the running
  agent's next turn (useful for steering or requesting a status update). The
  input reverts to goal entry when the run ends.
- **Judge (Q4):** shows pass/fail verdicts and failure reasons.

## Loop behaviour and limits

The Ralph-style loop is: `goal → evaluate → approve → agent → judge → pass? done
: retry with feedback`. All limits are **configurable per quadrant** (a value of
`0` means unlimited where applicable):

- `max_iterations`
- `max_runtime_minutes`
- `max_tokens`
- `max_cost`
- `max_consecutive_failures` (circuit breaker)
- `max_command_runtime_seconds`
- `max_judge_retries`
- `max_evaluator_retries`

When a limit trips, the run ends as a final failure with the reason recorded.

## Telegram notifications

Set `TELEGRAM_ENABLED=true`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_CHAT_ID` (or
point `bot_token_env`/`chat_id_env` at other variable names). Notifications are
sent only for **major lifecycle stages**: startup, goal submitted, evaluation
started/completed, clarification required, goal approved/rejected, agent
started/completed (per loop), judge started/passed/failed, retry started, run
paused/resumed/cancelled, final success/failure, and system errors.

Granular activity — per-tool agent checkpoints and verbose LLM interaction logs —
is shown in the TUI and persisted to `events.jsonl`, but is **not** sent to
Telegram, so the channel stays to meaningful state changes rather than every
tool call.

Telegram failures **never crash the run** — they are logged to
`telegram/notifications.jsonl` in the run directory and continue.

On startup the TUI **validates Telegram and sends a "Loop-Agent started" message**;
the result (sent / disabled / missing credentials / send failed) is shown in the
Goal quadrant so you know notifications are live before you submit a goal.

## Run persistence and audit

Every run is persisted under `.runs/<run-id>/`:

```
.runs/<run-id>/
  goal.txt                 original free-text goal
  goal_spec.json           normalized structured spec
  evaluator_output.json    raw evaluator output + parse diagnostics
  state.json               resumable run state
  events.jsonl             full event stream (all stages)
  final_report.md          human-readable summary
  agent/iterations/NNN/
    prompt.json, output.md, tool_calls.jsonl, command_outputs/, diffs.patch
  judge/evaluations/NNN/
    judge_report.json, tool_calls.jsonl, screenshots/, test_results/
  telegram/notifications.jsonl
```

Every shell command is logged with command, working directory, start/end time,
exit code, stdout, and stderr.

## Safety and tool permissions

Safe by default: shell, file deletion, network, browser, Playwright, package
install, and git are **off** unless enabled in config. Controls (per `agent`/
`judge`):

- Tool gates: `shell`, `file_edit`, `file_delete`, `network`, `browser`,
  `playwright`, `pytest`, `package_install`, `git`, `screenshot_eval`.
- Safety: `allow_file_delete`, `allow_shell_commands`, `allow_network`,
  `allow_package_install`, `allow_git_commit`,
  `require_confirmation_for_destructive_actions`, `max_files_without_gate`.
- A **path denylist** (default includes `.env`, `**/secrets/**`,
  `**/credentials/**`, `auth/**`, `payments/**`, `**/migrations/**`, ...) blocks
  edits/reads of sensitive files.
- Destructive shell commands (e.g. `rm -rf`, force pushes) require confirmation.
- File tools are confined to the workspace (no escaping via `..`).

The Agent and Judge get **no unlimited access** — only what config grants.

## Resuming a run

```bash
loop-agent runs                  # find the run id (interrupted runs show "resumable")
loop-agent run --resume <run-id>
```

Resuming reopens the same `.runs/<run-id>/` directory (continuing the audit
trail). Run state is **snapshotted after every stage** (`state.json`), so resume
skips any phase that already completed: if the goal was already evaluated and
approved, it jumps straight into the agent/judge loop using the saved
`GoalSpec` and continues iteration numbering past existing iterations. Only
phases that had not completed are re-run. Note: the agent's in-memory
conversation is not restored — a fresh agent continues from the current
workspace state.

## Inspecting logs

- Full event stream: `.runs/<run-id>/events.jsonl`
- Per-iteration agent artifacts: `.runs/<run-id>/agent/iterations/NNN/`
- Judge verdicts + evidence: `.runs/<run-id>/judge/evaluations/NNN/`
- Command outputs: `agent/iterations/NNN/command_outputs/`
- Telegram log: `.runs/<run-id>/telegram/notifications.jsonl`
- Summary: `.runs/<run-id>/final_report.md`

## Testing

```bash
pytest            # run the test suite
ruff check src/loop_agent tests
mypy
```

## Known limitations

- **Context separation** is enforced structurally: the judge only receives an
  evidence bundle, never the agent transcript.
- The vendored OpenAI-compatible adapter forwards `reasoning_effort` but not
  `temperature`/`max_tokens` (accepted in config for forward compatibility).
- Token/cost limits are enforced only if usage is reported; the vendored
  providers do not currently report token usage, so `max_tokens`/`max_cost`
  budgets are effectively advisory (runtime, iteration, and consecutive-failure
  limits are fully enforced).
- Heavy tools (Playwright, Pillow, browser-use) are optional; when not installed
  the corresponding tools skip cleanly and record the reason rather than failing.
- Resume skips already-completed phases (evaluation/approval) via `state.json`
  snapshots, but the agent runs fresh — the prior conversation is not restored.
- The TUI/orchestrator run locally and expose **no network endpoint**; there is
  no authentication surface to secure. If you add a server/endpoint, add
  authentication and access control.
