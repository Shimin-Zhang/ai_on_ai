"""Orchestrate multiple models running the same conversation in parallel."""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from bench.client import ModelResult
from bench.config import ModelConfig
from bench.conversation import Conversation


RunOne = Callable[[ModelConfig, Conversation], Awaitable[ModelResult]]


async def run_all(
    *,
    models: list[ModelConfig],
    conversation: Conversation,
    concurrency: int,
    run_one: RunOne,
) -> list[ModelResult]:
    """Run `conversation` against every `model` with a shared concurrency cap."""
    sem = asyncio.Semaphore(concurrency)

    async def wrapped(model: ModelConfig) -> ModelResult:
        async with sem:
            try:
                return await run_one(model, conversation)
            except Exception as e:  # noqa: BLE001
                return ModelResult(
                    model=model.id,
                    params={},
                    messages=(),
                    turns=(),
                    totals={
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "cost_usd": 0.0,
                        "wall_ms": 0,
                    },
                    error=f"{type(e).__name__}: {e}",
                )

    return await asyncio.gather(*(wrapped(m) for m in models))
