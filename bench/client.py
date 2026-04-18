"""Single-model OpenRouter API client with retry and partial-failure handling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bench.config import ModelConfig
from bench.conversation import Message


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
    usage = raw.get("usage", {})
    details = usage.get("completion_tokens_details", {})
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
