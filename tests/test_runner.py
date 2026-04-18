import asyncio

import pytest

from bench.client import ModelResult
from bench.config import ModelConfig
from bench.conversation import Conversation, Message
from bench.runner import run_all


def _model(mid: str) -> ModelConfig:
    return ModelConfig(
        id=mid, temperature=0.0, max_tokens=4096,
        reasoning_effort="off", reasoning_max_tokens=None,
    )


def _conv() -> Conversation:
    return Conversation(messages=(Message(role="user", content="Hi"),))


async def test_run_all_runs_every_model():
    async def fake_runner(model, conversation):
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    results = await run_all(
        models=[_model("a/b"), _model("c/d"), _model("e/f")],
        conversation=_conv(),
        concurrency=2,
        run_one=fake_runner,
    )
    ids = sorted(r.model for r in results)
    assert ids == ["a/b", "c/d", "e/f"]


async def test_run_all_respects_concurrency_limit():
    concurrent_now = 0
    max_concurrent = 0
    lock = asyncio.Lock()

    async def fake_runner(model, conversation):
        nonlocal concurrent_now, max_concurrent
        async with lock:
            concurrent_now += 1
            max_concurrent = max(max_concurrent, concurrent_now)
        await asyncio.sleep(0.05)
        async with lock:
            concurrent_now -= 1
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    await run_all(
        models=[_model(f"m/{i}") for i in range(6)],
        conversation=_conv(),
        concurrency=2,
        run_one=fake_runner,
    )
    assert max_concurrent == 2


async def test_run_all_one_failure_does_not_block_others():
    async def fake_runner(model, conversation):
        if model.id == "bad/model":
            return ModelResult(
                model=model.id, params={}, messages=(), turns=(),
                totals={"prompt_tokens": 0, "completion_tokens": 0,
                        "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
                error="boom",
            )
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    results = await run_all(
        models=[_model("good/1"), _model("bad/model"), _model("good/2")],
        conversation=_conv(),
        concurrency=3,
        run_one=fake_runner,
    )
    by_id = {r.model: r for r in results}
    assert by_id["good/1"].error is None
    assert by_id["good/2"].error is None
    assert by_id["bad/model"].error == "boom"


async def test_run_all_raised_exception_is_captured_as_error():
    async def fake_runner(model, conversation):
        if model.id == "explode/model":
            raise RuntimeError("internal crash")
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    results = await run_all(
        models=[_model("ok/1"), _model("explode/model")],
        conversation=_conv(),
        concurrency=2,
        run_one=fake_runner,
    )
    by_id = {r.model: r for r in results}
    assert by_id["ok/1"].error is None
    assert by_id["explode/model"].error is not None
    assert "internal crash" in by_id["explode/model"].error
