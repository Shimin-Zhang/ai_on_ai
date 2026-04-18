import json
from pathlib import Path

import httpx
import pytest
import respx

from bench.cli import main


@respx.mock
def test_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixtures_dir: Path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )

    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    out = tmp_path / "runs"

    exit_code = main([
        "run", str(conv),
        "--models", "test/model-a,test/model-b",
        "--out", str(out),
        "--concurrency", "2",
        "--retries", "1",
    ])
    assert exit_code == 0

    run_dirs = list(out.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "test__model-a.md").exists()
    assert (run_dir / "test__model-b.md").exists()
    assert (run_dir / "run.json").exists()


def test_cli_missing_api_key_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    exit_code = main([
        "run", str(conv),
        "--models", "test/m",
        "--out", str(tmp_path / "runs"),
    ])
    assert exit_code != 0
    captured = capsys.readouterr()
    assert "OPENROUTER_API_KEY" in captured.err


def test_cli_no_models_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    # Also prevent user/project config from leaking a default_models list.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    exit_code = main([
        "run", str(conv),
        "--out", str(tmp_path / "runs"),
    ])
    assert exit_code != 0


def test_cli_malformed_conversation_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    conv = tmp_path / "convo.md"
    conv.write_text("# system\nI am helpful.\n")  # no user turn
    exit_code = main([
        "run", str(conv),
        "--models", "test/m",
        "--out", str(tmp_path / "runs"),
    ])
    assert exit_code != 0
    captured = capsys.readouterr()
    assert "user" in captured.err.lower()


@respx.mock
def test_cli_any_model_failure_returns_exit_code_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": "nope"})
    )
    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    exit_code = main([
        "run", str(conv),
        "--models", "test/m",
        "--out", str(tmp_path / "runs"),
        "--retries", "1",
    ])
    assert exit_code == 1
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "test__m.json").exists()
