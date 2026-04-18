"""CLI entry point for the bench tool."""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

from openai import AsyncOpenAI

from bench.client import run_model
from bench.config import ConfigError, resolve_config
from bench.conversation import ConversationError, parse
from bench.output import make_run_dir, write_run
from bench.runner import run_all

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench",
        description="OpenRouter multi-model conversation benchmarking",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run a conversation against multiple models")
    run.add_argument("conversation", help="Path to conversation .md file")
    run.add_argument("--models", default=None,
                     help="Comma-separated list of model IDs")
    run.add_argument("--out", default="runs",
                     help="Output directory (default: ./runs)")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--concurrency", type=int, default=5)
    run.add_argument("--retries", type=int, default=3)
    run.add_argument("--reasoning-effort",
                     choices=["off", "low", "medium", "high"], default="off")
    run.add_argument("--reasoning-max-tokens", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd != "run":
        parser.error(f"unknown subcommand: {args.cmd}")

    try:
        return asyncio.run(_run_command(args))
    except (ConfigError, ConversationError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


async def _run_command(args: argparse.Namespace) -> int:
    conv_path = Path(args.conversation)
    try:
        conversation = parse(conv_path.read_text())
    except FileNotFoundError:
        print(f"error: conversation file not found: {conv_path}", file=sys.stderr)
        return 2
    except ConversationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    cli_models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else None
    )

    project_cfg = Path.cwd() / "bench.toml"
    user_cfg = Path.home() / ".config" / "bench" / "models.toml"

    try:
        config = resolve_config(
            conversation_path=conv_path,
            cli_models=cli_models,
            out_dir=Path(args.out),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            retries=args.retries,
            reasoning_effort=args.reasoning_effort,
            reasoning_max_tokens=args.reasoning_max_tokens,
            project_config_path=project_cfg if project_cfg.exists() else None,
            user_config_path=user_cfg if user_cfg.exists() else None,
        )
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc)
    run_dir = make_run_dir(
        out_dir=config.out_dir,
        conversation_path=config.conversation_path,
        now_iso=started.strftime("%Y-%m-%dT%H:%M:%S"),
    )

    client = AsyncOpenAI(
        api_key=config.api_key,
        base_url=_OPENROUTER_BASE_URL,
        max_retries=0,  # our retry logic is in client.py
    )
    try:
        async def run_one(model, conv):
            return await run_model(
                client=client, model=model, conversation=conv,
                retries=config.retries,
            )

        results = await run_all(
            models=list(config.models),
            conversation=conversation,
            concurrency=config.concurrency,
            run_one=run_one,
        )
    finally:
        await client.close()

    finished = datetime.now(timezone.utc)
    write_run(
        run_dir=run_dir,
        config=config,
        conversation=conversation,
        results=results,
        started_at=started.isoformat().replace("+00:00", "Z"),
        finished_at=finished.isoformat().replace("+00:00", "Z"),
    )

    failures = [r for r in results if r.error is not None]
    print(f"wrote {run_dir}")
    for r in results:
        status = "ok" if r.error is None else f"FAIL ({r.error})"
        print(f"  {r.model}: {status}")
    if failures:
        print(f"{len(failures)}/{len(results)} model(s) failed", file=sys.stderr)
        return 1
    return 0
