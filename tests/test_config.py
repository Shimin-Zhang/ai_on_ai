from pathlib import Path

import pytest

from bench.config import (
    ConfigError,
    ModelConfig,
    RunConfig,
    resolve_config,
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content)
    return p


def test_cli_models_override_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", 'default_models = ["a/b"]\n')
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=["x/y", "z/w"],
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=None,
    )
    assert [m.id for m in cfg.models] == ["x/y", "z/w"]


def test_falls_back_to_project_config_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", 'default_models = ["a/b", "c/d"]\n')
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=None,
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=None,
    )
    assert [m.id for m in cfg.models] == ["a/b", "c/d"]


def test_project_config_overrides_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    user_toml = _write(tmp_path, "user.toml", 'default_models = ["user/model"]\n')
    project_toml = _write(tmp_path, "bench.toml", 'default_models = ["project/model"]\n')
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=None,
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=user_toml,
    )
    assert [m.id for m in cfg.models] == ["project/model"]


def test_per_model_overrides_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", """
default_models = ["a/b", "c/d"]

[[models]]
id = "a/b"
reasoning_effort = "high"
temperature = 0.2
""".strip())
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=None,
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=None,
    )
    ab = next(m for m in cfg.models if m.id == "a/b")
    cd = next(m for m in cfg.models if m.id == "c/d")
    assert ab.reasoning_effort == "high"
    assert ab.temperature == 0.2
    assert cd.reasoning_effort == "off"
    assert cd.temperature == 0.0


def test_missing_api_key_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_empty_models_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="no models"):
        resolve_config(
            conversation_path=conv,
            cli_models=None,
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_bad_reasoning_effort_in_override_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", """
default_models = ["a/b"]

[[models]]
id = "a/b"
reasoning_effort = "extreme"
""".strip())
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="reasoning_effort"):
        resolve_config(
            conversation_path=conv,
            cli_models=None,
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=project_toml,
            user_config_path=None,
        )


def test_bad_reasoning_effort_at_top_level_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="reasoning_effort"):
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="bogus",  # type: ignore[arg-type]
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_retries_zero_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="retries"):
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=0,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_concurrency_zero_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="concurrency"):
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=0,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_malformed_toml_raises_config_error_with_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    bad_toml = _write(tmp_path, "bench.toml", "this is = not valid = toml\n[[[[\n")
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="malformed TOML"):
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=bad_toml,
            user_config_path=None,
        )
    # Path should be in the error message
    try:
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=bad_toml,
            user_config_path=None,
        )
    except ConfigError as e:
        assert "bench.toml" in str(e)
