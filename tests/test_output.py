import hashlib
import json
from pathlib import Path

import pytest

from bench.client import ModelResult, TurnMetadata
from bench.config import ModelConfig, RunConfig
from bench.conversation import Conversation, Message
from bench.output import make_run_dir, write_run, slugify_filename, slugify_model


def test_slugify_filename_simple():
    assert slugify_filename("quicksort.md") == "quicksort"


def test_slugify_filename_spaces_and_caps():
    assert slugify_filename("My Quicksort Test.md") == "my-quicksort-test"


def test_slugify_filename_special_chars():
    assert slugify_filename("test!@#$.md") == "test"


def test_slugify_model_replaces_slash():
    assert slugify_model("anthropic/claude-opus-4.7") == "anthropic__claude-opus-4.7"


def test_make_run_dir_creates_directory(tmp_path: Path):
    conv_path = tmp_path / "quicksort.md"
    conv_path.write_text("# user\nHi")
    run_dir = make_run_dir(
        out_dir=tmp_path / "runs",
        conversation_path=conv_path,
        now_iso="2026-04-17T14:30:22",
    )
    assert run_dir.exists()
    assert run_dir.is_dir()
    assert run_dir.name == "2026-04-17-143022-quicksort"
    assert run_dir.parent == tmp_path / "runs"


def _sample_run_config(tmp_path: Path) -> RunConfig:
    conv_path = tmp_path / "c.md"
    conv_path.write_text("# user\nHi")
    return RunConfig(
        conversation_path=conv_path,
        models=(
            ModelConfig(id="a/b", temperature=0.0, max_tokens=4096,
                        reasoning_effort="off", reasoning_max_tokens=None),
        ),
        out_dir=tmp_path / "runs",
        concurrency=2,
        retries=3,
        api_key="k",
        global_temperature=0.0,
        global_max_tokens=4096,
        global_reasoning_effort="off",
        global_reasoning_max_tokens=None,
    )


def _sample_result() -> ModelResult:
    return ModelResult(
        model="a/b",
        params={"temperature": 0.0, "max_tokens": 4096, "reasoning": None},
        messages=(
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Hello!"),
        ),
        turns=(
            TurnMetadata(index=0, latency_ms=120, prompt_tokens=5, completion_tokens=2,
                         reasoning_tokens=None, finish_reason="stop", cost_usd=0.0001,
                         empty=False),
        ),
        totals={"prompt_tokens": 5, "completion_tokens": 2, "reasoning_tokens": 0,
                "cost_usd": 0.0001, "wall_ms": 120},
        error=None,
    )


def test_write_run_produces_expected_files(tmp_path: Path):
    cfg = _sample_run_config(tmp_path)
    result = _sample_result()
    run_dir = make_run_dir(
        out_dir=cfg.out_dir,
        conversation_path=cfg.conversation_path,
        now_iso="2026-04-17T14:30:22",
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))

    write_run(
        run_dir=run_dir,
        config=cfg,
        conversation=conv,
        results=[result],
        started_at="2026-04-17T14:30:22Z",
        finished_at="2026-04-17T14:30:48Z",
    )

    assert (run_dir / "run.json").exists()
    assert (run_dir / "a__b.md").exists()
    assert (run_dir / "a__b.json").exists()

    md = (run_dir / "a__b.md").read_text()
    assert "# user" in md
    assert "# assistant" in md
    assert "Hello!" in md

    per_model = json.loads((run_dir / "a__b.json").read_text())
    assert per_model["model"] == "a/b"
    assert per_model["error"] is None
    assert per_model["totals"]["prompt_tokens"] == 5
    assert len(per_model["messages"]) == 2

    run_manifest = json.loads((run_dir / "run.json").read_text())
    assert run_manifest["results"] == {"a/b": "ok"}
    expected_hash = hashlib.sha256(cfg.conversation_path.read_bytes()).hexdigest()
    assert run_manifest["conversation_sha256"] == expected_hash
    assert run_manifest["started_at"] == "2026-04-17T14:30:22Z"


def test_write_run_failed_model_gets_error_block(tmp_path: Path):
    cfg = _sample_run_config(tmp_path)
    result = ModelResult(
        model="a/b",
        params={},
        messages=(Message(role="user", content="Hi"),),
        turns=(),
        totals={"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                "cost_usd": 0.0, "wall_ms": 0},
        error="HTTP 429: rate limited",
    )
    run_dir = make_run_dir(
        out_dir=cfg.out_dir,
        conversation_path=cfg.conversation_path,
        now_iso="2026-04-17T14:30:22",
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    write_run(
        run_dir=run_dir,
        config=cfg,
        conversation=conv,
        results=[result],
        started_at="2026-04-17T14:30:22Z",
        finished_at="2026-04-17T14:30:48Z",
    )
    md = (run_dir / "a__b.md").read_text()
    assert "# error" in md
    assert "HTTP 429: rate limited" in md

    run_manifest = json.loads((run_dir / "run.json").read_text())
    assert "failed" in run_manifest["results"]["a/b"]
