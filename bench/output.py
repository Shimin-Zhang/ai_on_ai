"""Write run artifacts: run.json, per-model .md and .json."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from bench.client import ModelResult
from bench.config import RunConfig
from bench.conversation import Conversation, Message, render, render_with_error


def slugify_filename(name: str) -> str:
    """Slug from a filename: stem, lowercased, non-alnum -> -, collapsed."""
    stem = Path(name).stem
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return slug


def slugify_model(model_id: str) -> str:
    return model_id.replace("/", "__")


def make_run_dir(
    *,
    out_dir: Path,
    conversation_path: Path,
    now_iso: str,
) -> Path:
    """Create and return runs/<YYYY-MM-DD-HHMMSS>-<slug>/."""
    date, _, time_ = now_iso.partition("T")
    timestamp = f"{date}-{time_.replace(':', '')[:6]}"
    slug = slugify_filename(conversation_path.name)
    run_dir = out_dir / f"{timestamp}-{slug}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _result_to_conversation(result: ModelResult) -> Conversation:
    return Conversation(messages=result.messages)


def _messages_to_json(messages: tuple[Message, ...]) -> list[dict]:
    out = []
    for m in messages:
        d: dict = {"role": m.role, "content": m.content}
        if m.reasoning is not None:
            d["reasoning"] = m.reasoning
        out.append(d)
    return out


def _turns_to_json(turns) -> list[dict]:
    return [asdict(t) for t in turns]


def write_run(
    *,
    run_dir: Path,
    config: RunConfig,
    conversation: Conversation,
    results: list[ModelResult],
    started_at: str,
    finished_at: str,
) -> None:
    """Write run.json + per-model .md and .json files into run_dir."""
    for result in results:
        slug = slugify_model(result.model)
        conv = _result_to_conversation(result)
        if result.error:
            md_text = render_with_error(conv, result.error)
        else:
            md_text = render(conv)
        (run_dir / f"{slug}.md").write_text(md_text)
        per_model = {
            "model": result.model,
            "params": result.params,
            "messages": _messages_to_json(result.messages),
            "turns": _turns_to_json(result.turns),
            "totals": result.totals,
            "error": result.error,
        }
        (run_dir / f"{slug}.json").write_text(
            json.dumps(per_model, indent=2) + "\n"
        )

    conv_bytes = config.conversation_path.read_bytes()
    manifest = {
        "started_at": started_at,
        "finished_at": finished_at,
        "conversation_path": str(config.conversation_path),
        "conversation_sha256": hashlib.sha256(conv_bytes).hexdigest(),
        "models": [
            {
                "id": m.id,
                "temperature": m.temperature,
                "max_tokens": m.max_tokens,
                "reasoning_effort": m.reasoning_effort,
                "reasoning_max_tokens": m.reasoning_max_tokens,
            }
            for m in config.models
        ],
        "params": {
            "temperature": config.global_temperature,
            "max_tokens": config.global_max_tokens,
            "reasoning_effort": config.global_reasoning_effort,
            "reasoning_max_tokens": config.global_reasoning_max_tokens,
        },
        "concurrency": config.concurrency,
        "retries": config.retries,
        "results": {
            r.model: ("ok" if r.error is None else f"failed: {r.error}")
            for r in results
        },
    }
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
