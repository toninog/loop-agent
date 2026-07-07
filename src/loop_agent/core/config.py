"""Per-quadrant configuration models and layered loading.

Configuration is resolved with the precedence ``defaults -> YAML file -> env
overrides``. Every field has a sensible default so a completely empty (or
missing) config still yields a usable :class:`AppConfig`. Loading never raises on
missing optional values; unknown keys are ignored rather than rejected so a
slightly out-of-date config file cannot crash the system.

Environment overrides use the prefix ``LOOPAGENT__`` with ``__`` as the nesting
delimiter, e.g. ``LOOPAGENT__AGENT__MODEL__NAME=gpt-5.5`` overrides
``agent.model.name``. A few well-known convenience variables (``TELEGRAM_*``)
are also honoured.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ProviderName = Literal["openai", "openai_compatible", "anthropic", "fake"]

ENV_PREFIX = "LOOPAGENT__"
ENV_DELIMITER = "__"

DEFAULT_PATH_DENYLIST: tuple[str, ...] = (
    ".env",
    ".env.*",
    "**/secrets/**",
    "**/credentials/**",
    "**/*_key*",
    "**/*_secret*",
    "auth/**",
    "payments/**",
    "billing/**",
    "**/migrations/**",
    ".terraform/**",
    "k8s/production/**",
)


class _Base(BaseModel):
    """Base model that ignores unknown keys for forward/backward compatibility."""

    model_config = ConfigDict(extra="ignore")


class ModelConfig(_Base):
    """LLM provider/model settings for a single quadrant."""

    provider: ProviderName = "openai_compatible"
    name: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None
    temperature: float = 0.2
    max_tokens: int = 4000
    timeout_seconds: float = 60.0
    max_retries: int = 2
    reasoning_effort: str | None = None


class LoopLimits(_Base):
    """Configurable loop limits and circuit-breaker thresholds.

    A value of ``0`` means "unlimited" for the token/cost/runtime budgets.
    """

    max_iterations: int = 10
    max_runtime_minutes: int = 90
    max_tokens: int = 0
    max_cost: float = 0.0
    max_consecutive_failures: int = 3
    max_command_runtime_seconds: float = 120.0
    max_judge_retries: int = 2
    max_evaluator_retries: int = 2


class ToolPermissions(_Base):
    """Per-quadrant tool permission gates (safe by default)."""

    shell: bool = False
    file_edit: bool = True
    file_delete: bool = False
    network: bool = False
    browser: bool = False
    playwright: bool = False
    pytest: bool = True
    package_install: bool = False
    git: bool = False
    screenshot_eval: bool = False


class SafetyConfig(_Base):
    """Config-driven safety controls for risky/destructive actions."""

    allow_file_delete: bool = False
    allow_shell_commands: bool = True
    allow_network: bool = False
    allow_package_install: bool = False
    allow_git_commit: bool = False
    require_confirmation_for_destructive_actions: bool = True
    path_denylist: list[str] = Field(default_factory=lambda: list(DEFAULT_PATH_DENYLIST))
    max_files_without_gate: int = 10
    allowed_commands: list[str] = Field(default_factory=list)
    denied_commands: list[str] = Field(default_factory=list)


class WorkspaceConfig(_Base):
    """Workspace behaviour.

    Defaults to the current working directory. When ``projects_dir`` is set,
    loop-agent manages project subdirectories under that path — each project
    becomes a separate workspace. Projects can be created/switched from the TUI
    or via Telegram.
    """

    default: str = "current_working_directory"
    path: str | None = None
    projects_dir: str | None = None


class GoalConfig(_Base):
    """Configuration for the Goal quadrant."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    system_prompt: str | None = None
    logging_level: str = "INFO"


class GoalEvaluatorConfig(_Base):
    """Configuration for the Goal Evaluator quadrant."""

    model: ModelConfig = Field(
        default_factory=lambda: ModelConfig(temperature=0.1, max_tokens=8000)
    )
    system_prompt: str | None = None
    limits: LoopLimits = Field(default_factory=LoopLimits)
    logging_level: str = "INFO"


class AgentConfig(_Base):
    """Configuration for the Agent quadrant."""

    model: ModelConfig = Field(
        default_factory=lambda: ModelConfig(temperature=0.2, max_tokens=16000)
    )
    system_prompt: str | None = None
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    limits: LoopLimits = Field(default_factory=LoopLimits)
    tools: ToolPermissions = Field(default_factory=ToolPermissions)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    logging_level: str = "INFO"


class JudgeConfig(_Base):
    """Configuration for the Judge quadrant."""

    model: ModelConfig = Field(
        default_factory=lambda: ModelConfig(temperature=0.0, max_tokens=12000)
    )
    system_prompt: str | None = None
    limits: LoopLimits = Field(default_factory=LoopLimits)
    tools: ToolPermissions = Field(
        default_factory=lambda: ToolPermissions(shell=False, file_edit=False, pytest=True)
    )
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    logging_level: str = "INFO"


class TelegramConfig(_Base):
    """Telegram notification settings. Credentials come from named env vars."""

    enabled: bool = False
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "TELEGRAM_CHAT_ID"
    api_base_url: str = "https://api.telegram.org"
    timeout_seconds: float = 10.0

    def bot_token(self, env: Mapping[str, str] | None = None) -> str | None:
        """Return the bot token read from the configured env var, if present."""
        source = env if env is not None else os.environ
        value = source.get(self.bot_token_env)
        return value or None

    def chat_id(self, env: Mapping[str, str] | None = None) -> str | None:
        """Return the chat id read from the configured env var, if present."""
        source = env if env is not None else os.environ
        value = source.get(self.chat_id_env)
        return value or None


class AppConfig(_Base):
    """Top-level configuration aggregating all quadrant configs."""

    goal: GoalConfig = Field(default_factory=GoalConfig)
    goal_evaluator: GoalEvaluatorConfig = Field(default_factory=GoalEvaluatorConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    runs_dir: str = ".runs"

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> AppConfig:
        """Load configuration applying defaults -> YAML -> env overrides.

        ``path`` may point to a YAML file; if ``None`` the loader looks for
        ``loop-agent.yaml`` or ``loop-agent.yml`` in the current directory. A
        missing file is not an error -- defaults are used.
        """
        env_map = dict(env) if env is not None else dict(os.environ)
        merged: dict[str, Any] = cls().model_dump()

        yaml_path = _resolve_config_path(path, env_map)
        if yaml_path is not None and yaml_path.is_file():
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            if isinstance(raw, Mapping):
                _deep_merge(merged, dict(raw))

        env_overrides = _env_to_nested(env_map)
        _deep_merge(merged, env_overrides)

        return cls.model_validate(merged)


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> dict[str, str]:
    """Load a ``.env`` file into ``os.environ`` and return the parsed pairs.

    Parses simple ``KEY=VALUE`` lines (``#`` comments, blank lines, optional
    ``export`` prefix, and surrounding quotes are handled). By default existing
    environment variables take precedence (``override=False``); pass
    ``override=True`` to let the file win. A missing file is a no-op.
    """
    env_path = Path(path)
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        line = line.removeprefix("export ").strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        parsed[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return parsed


def _resolve_config_path(
    path: str | Path | None, env: Mapping[str, str]
) -> Path | None:
    if path is not None:
        return Path(path)
    env_path = env.get("LOOP_AGENT_CONFIG")
    if env_path:
        return Path(env_path)
    for candidate in ("loop-agent.yaml", "loop-agent.yml"):
        candidate_path = Path(candidate)
        if candidate_path.is_file():
            return candidate_path
    return None


def _deep_merge(target: MutableMapping[str, Any], source: Mapping[str, Any]) -> None:
    """Recursively merge ``source`` into ``target`` in place."""
    for key, value in source.items():
        existing = target.get(key)
        if isinstance(existing, MutableMapping) and isinstance(value, Mapping):
            _deep_merge(existing, dict(value))
        else:
            target[key] = value


def _env_to_nested(env: Mapping[str, str]) -> dict[str, Any]:
    """Translate ``LOOPAGENT__A__B=value`` and TELEGRAM_* vars to nested dicts."""
    nested: dict[str, Any] = {}
    for raw_key, value in env.items():
        if raw_key.startswith(ENV_PREFIX):
            path_part = raw_key[len(ENV_PREFIX) :]
            keys = [segment.lower() for segment in path_part.split(ENV_DELIMITER) if segment]
            if keys:
                _set_nested(nested, keys, value)

    # Convenience variables.
    if "TELEGRAM_ENABLED" in env:
        _set_nested(nested, ["telegram", "enabled"], env["TELEGRAM_ENABLED"])
    return nested


def _set_nested(target: dict[str, Any], keys: list[str], value: Any) -> None:
    cursor = target
    for key in keys[:-1]:
        node = cursor.get(key)
        if not isinstance(node, dict):
            node = {}
            cursor[key] = node
        cursor = node
    cursor[keys[-1]] = value
