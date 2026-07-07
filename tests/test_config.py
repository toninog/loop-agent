"""Tests for the per-quadrant configuration system."""

from __future__ import annotations

from pathlib import Path

from loop_agent.core.config import DEFAULT_PATH_DENYLIST, AppConfig


def test_defaults_when_no_file_and_no_env() -> None:
    config = AppConfig.load(path=Path("does-not-exist.yaml"), env={})
    assert config.agent.limits.max_iterations == 10
    assert config.agent.tools.file_edit is True
    assert config.agent.tools.shell is False  # safe by default
    assert config.judge.model.temperature == 0.0
    assert config.telegram.enabled is False
    assert list(config.agent.safety.path_denylist) == list(DEFAULT_PATH_DENYLIST)


def test_yaml_overrides_defaults(tmp_path: Path) -> None:
    yaml_file = tmp_path / "loop-agent.yaml"
    yaml_file.write_text(
        """
agent:
  model:
    provider: anthropic
    name: claude-x
    temperature: 0.5
  limits:
    max_iterations: 4
  tools:
    shell: true
judge:
  limits:
    max_judge_retries: 5
telegram:
  enabled: true
  bot_token_env: MY_TOKEN
""",
        encoding="utf-8",
    )
    config = AppConfig.load(path=yaml_file, env={})
    assert config.agent.model.provider == "anthropic"
    assert config.agent.model.name == "claude-x"
    assert config.agent.model.temperature == 0.5
    assert config.agent.limits.max_iterations == 4
    assert config.agent.tools.shell is True
    # Untouched fields retain defaults.
    assert config.agent.tools.file_edit is True
    assert config.judge.limits.max_judge_retries == 5
    assert config.telegram.enabled is True
    assert config.telegram.bot_token_env == "MY_TOKEN"


def test_env_overrides_yaml(tmp_path: Path) -> None:
    yaml_file = tmp_path / "loop-agent.yaml"
    yaml_file.write_text(
        "agent:\n  model:\n    name: from-yaml\n  limits:\n    max_iterations: 3\n",
        encoding="utf-8",
    )
    env = {
        "LOOPAGENT__AGENT__MODEL__NAME": "from-env",
        "LOOPAGENT__AGENT__LIMITS__MAX_ITERATIONS": "7",
        "LOOPAGENT__AGENT__MODEL__TEMPERATURE": "0.9",
        "TELEGRAM_ENABLED": "true",
    }
    config = AppConfig.load(path=yaml_file, env=env)
    assert config.agent.model.name == "from-env"
    assert config.agent.limits.max_iterations == 7  # coerced str -> int
    assert config.agent.model.temperature == 0.9  # coerced str -> float
    assert config.telegram.enabled is True  # coerced str -> bool


def test_missing_optional_values_do_not_crash(tmp_path: Path) -> None:
    yaml_file = tmp_path / "loop-agent.yaml"
    # Only a partial section; everything else must default.
    yaml_file.write_text("goal_evaluator:\n  model:\n    name: only-name\n", encoding="utf-8")
    config = AppConfig.load(path=yaml_file, env={})
    assert config.goal_evaluator.model.name == "only-name"
    assert config.goal_evaluator.limits.max_evaluator_retries == 2
    assert config.agent.model.name == "gpt-4o-mini"


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    yaml_file = tmp_path / "loop-agent.yaml"
    yaml_file.write_text(
        "agent:\n  unknown_field: 123\n  model:\n    name: keep\nbogus_section: true\n",
        encoding="utf-8",
    )
    config = AppConfig.load(path=yaml_file, env={})
    assert config.agent.model.name == "keep"


def test_telegram_token_and_chat_id_read_from_named_env() -> None:
    config = AppConfig.load(path=Path("nope.yaml"), env={})
    env = {"TELEGRAM_BOT_TOKEN": "secret-token", "TELEGRAM_CHAT_ID": "12345"}
    assert config.telegram.bot_token(env) == "secret-token"
    assert config.telegram.chat_id(env) == "12345"
    assert config.telegram.bot_token({}) is None


def test_example_config_loads(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[1] / "config.example.yaml"
    if not example.is_file():
        return
    config = AppConfig.load(path=example, env={})
    assert config.agent.model.name != ""


def test_load_dotenv_populates_environ(tmp_path: Path, monkeypatch) -> None:
    from loop_agent.core.config import load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "TELEGRAM_ENABLED=true\n"
        'TELEGRAM_BOT_TOKEN="tok-123"\n'
        "export OPENAI_API_KEY='sk-abc'\n"
        "\n"
        "BLANKLINE_IGNORED\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TELEGRAM_ENABLED", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    parsed = load_dotenv(env_file)
    assert parsed["TELEGRAM_ENABLED"] == "true"
    assert parsed["TELEGRAM_BOT_TOKEN"] == "tok-123"  # quotes stripped
    assert parsed["OPENAI_API_KEY"] == "sk-abc"  # export prefix + quotes handled
    import os

    assert os.environ["TELEGRAM_ENABLED"] == "true"
    assert os.environ["TELEGRAM_BOT_TOKEN"] == "tok-123"


def test_load_dotenv_existing_env_wins(tmp_path: Path, monkeypatch) -> None:
    from loop_agent.core.config import load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text("MYKEY=from_file\n", encoding="utf-8")
    monkeypatch.setenv("MYKEY", "from_env")
    load_dotenv(env_file)
    import os

    assert os.environ["MYKEY"] == "from_env"  # existing env not overridden
    load_dotenv(env_file, override=True)
    assert os.environ["MYKEY"] == "from_file"


def test_dotenv_then_config_enables_telegram(tmp_path: Path, monkeypatch) -> None:
    from loop_agent.core.config import load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text("TELEGRAM_ENABLED=true\n", encoding="utf-8")
    monkeypatch.delenv("TELEGRAM_ENABLED", raising=False)
    load_dotenv(env_file)
    import os

    config = AppConfig.load(path=tmp_path / "none.yaml", env=dict(os.environ))
    assert config.telegram.enabled is True
