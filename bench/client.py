"""Single-model OpenRouter API client with retry and partial-failure handling."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable, Awaitable

import httpx
from openai import AsyncOpenAI, APIStatusError, APIConnectionError, APITimeoutError

from bench.config import ModelConfig
from bench.conversation import Conversation, Message


@dataclass(frozen=True)
class ParsedResponse:
    content: str
    reasoning: str | None
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    cost_usd: float | None
    empty: bool


def build_request(model: ModelConfig, messages: list[Message]) -> dict[str, Any]:
    """Build an OpenRouter chat completions request body."""
    req: dict[str, Any] = {
        "model": model.id,
        "messages": [
            {"role": m.role, "content": m.content}
            for m in messages
        ],
        "temperature": model.temperature,
        "max_tokens": model.max_tokens,
    }
    if model.reasoning_effort != "off":
        reasoning: dict[str, Any] = {"effort": model.reasoning_effort}
        if model.reasoning_max_tokens is not None:
            reasoning["max_tokens"] = model.reasoning_max_tokens
        req["reasoning"] = reasoning
    return req


def parse_response(raw: dict[str, Any]) -> ParsedResponse:
    """Parse an OpenRouter chat completions response."""
    choice = raw["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or None
    finish = choice.get("finish_reason", "stop")
    usage = raw.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return ParsedResponse(
        content=content,
        reasoning=reasoning,
        finish_reason=finish,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        reasoning_tokens=details.get("reasoning_tokens"),
        cost_usd=usage.get("cost"),
        empty=(content == ""),
    )


RETRYABLE_STATUS = {429, 500, 501, 502, 503, 504}
NON_RETRYABLE_STATUS = {400, 401, 403, 404}


@dataclass(frozen=True)
class TurnMetadata:
    index: int
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    finish_reason: str
    cost_usd: float | None
    empty: bool


@dataclass(frozen=True)
class ModelResult:
    model: str
    params: dict[str, Any]
    messages: tuple[Message, ...]
    turns: tuple[TurnMetadata, ...]
    totals: dict[str, Any]
    error: str | None


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _call_once(
    client: AsyncOpenAI,
    req: dict[str, Any],
) -> dict[str, Any]:
    """Call the chat completions endpoint and return the parsed JSON dict."""
    req = dict(req)
    extra_body: dict[str, Any] = {}
    if "reasoning" in req:
        extra_body["reasoning"] = req.pop("reasoning")
    resp = await client.chat.completions.with_raw_response.create(
        **req,
        extra_body=extra_body or None,
    )
    return resp.parse().model_dump()


def _is_retryable_status(status: int) -> bool:
    if status in NON_RETRYABLE_STATUS:
        return False
    return status in RETRYABLE_STATUS


async def _run_one_turn(
    client: AsyncOpenAI,
    model: ModelConfig,
    messages: list[Message],
    retries: int,
    sleep: Callable[[float], Awaitable[None]],
) -> tuple[ParsedResponse, int]:
    """Run a single turn with retries. Returns (parsed, latency_ms)."""
    req = build_request(model, messages)
    last_error: Exception | None = None
    for attempt in range(retries):
        start = time.perf_counter()
        try:
            raw = await _call_once(client, req)
            latency_ms = int((time.perf_counter() - start) * 1000)
            return parse_response(raw), latency_ms
        except APIStatusError as e:
            last_error = e
            if not _is_retryable_status(e.status_code):
                raise
        except (APITimeoutError, APIConnectionError, httpx.TimeoutException, httpx.ConnectError) as e:
            last_error = e
        if attempt < retries - 1:
            await sleep(2 ** attempt)
    assert last_error is not None
    raise last_error


def _format_error(e: Exception) -> str:
    if isinstance(e, APIStatusError):
        return f"HTTP {e.status_code}: {e.message}"
    return f"{type(e).__name__}: {e}"


async def run_model(
    *,
    client: AsyncOpenAI,
    model: ModelConfig,
    conversation: Conversation,
    retries: int,
    _sleep: Callable[[float], Any] | None = None,
) -> ModelResult:
    """Run the full scripted conversation against one model."""
    sleep_fn: Callable[[float], Awaitable[None]]
    if _sleep is None:
        sleep_fn = _default_sleep
    else:
        async def sleep_fn(s: float) -> None:  # type: ignore[no-redef]
            result = _sleep(s)
            if asyncio.iscoroutine(result):
                await result

    input_msgs = list(conversation.messages)
    result_msgs: list[Message] = []
    turns: list[TurnMetadata] = []
    totals: dict[str, Any] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "wall_ms": 0,
    }
    error: str | None = None
    turn_index = 0

    for i, m in enumerate(input_msgs):
        result_msgs.append(m)
        needs_reply = m.role == "user" and (
            i + 1 >= len(input_msgs) or input_msgs[i + 1].role != "assistant"
        )
        if not needs_reply:
            continue
        try:
            parsed, latency_ms = await _run_one_turn(
                client, model, result_msgs, retries, sleep_fn,
            )
        except Exception as e:  # noqa: BLE001
            error = _format_error(e)
            break
        result_msgs.append(Message(
            role="assistant",
            content=parsed.content,
            reasoning=parsed.reasoning,
        ))
        turns.append(TurnMetadata(
            index=turn_index,
            latency_ms=latency_ms,
            prompt_tokens=parsed.prompt_tokens,
            completion_tokens=parsed.completion_tokens,
            reasoning_tokens=parsed.reasoning_tokens,
            finish_reason=parsed.finish_reason,
            cost_usd=parsed.cost_usd,
            empty=parsed.empty,
        ))
        totals["prompt_tokens"] += parsed.prompt_tokens
        totals["completion_tokens"] += parsed.completion_tokens
        totals["reasoning_tokens"] += parsed.reasoning_tokens or 0
        if parsed.cost_usd is not None:
            totals["cost_usd"] += parsed.cost_usd
        totals["wall_ms"] += latency_ms
        turn_index += 1

    return ModelResult(
        model=model.id,
        params={
            "temperature": model.temperature,
            "max_tokens": model.max_tokens,
            "reasoning": (
                {"effort": model.reasoning_effort,
                 "max_tokens": model.reasoning_max_tokens}
                if model.reasoning_effort != "off"
                else None
            ),
        },
        messages=tuple(result_msgs),
        turns=tuple(turns),
        totals=totals,
        error=error,
    )
