import json
from pathlib import Path

import pytest

from bench.client import build_request, parse_response
from bench.config import ModelConfig
from bench.conversation import Message


def _model(**kwargs) -> ModelConfig:
    defaults = dict(
        id="test/model",
        temperature=0.0,
        max_tokens=4096,
        reasoning_effort="off",
        reasoning_max_tokens=None,
    )
    defaults.update(kwargs)
    return ModelConfig(**defaults)


def test_build_request_basic():
    req = build_request(
        _model(),
        messages=[
            Message(role="user", content="Hi"),
        ],
    )
    assert req["model"] == "test/model"
    assert req["temperature"] == 0.0
    assert req["max_tokens"] == 4096
    assert req["messages"] == [{"role": "user", "content": "Hi"}]
    assert "reasoning" not in req


def test_build_request_drops_assistant_reasoning():
    req = build_request(
        _model(),
        messages=[
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Hello!", reasoning="thought about greetings"),
        ],
    )
    assert req["messages"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]


def test_build_request_with_reasoning_effort():
    req = build_request(
        _model(reasoning_effort="high"),
        messages=[Message(role="user", content="Hi")],
    )
    assert req["reasoning"] == {"effort": "high"}


def test_build_request_with_reasoning_max_tokens():
    req = build_request(
        _model(reasoning_effort="high", reasoning_max_tokens=2000),
        messages=[Message(role="user", content="Hi")],
    )
    assert req["reasoning"] == {"effort": "high", "max_tokens": 2000}


def test_build_request_reasoning_off_omits_param():
    req = build_request(
        _model(reasoning_effort="off", reasoning_max_tokens=2000),
        messages=[Message(role="user", content="Hi")],
    )
    assert "reasoning" not in req


def test_parse_response_basic(fixtures_dir: Path):
    raw = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    parsed = parse_response(raw)
    assert parsed.content == "Hello!"
    assert parsed.reasoning is None
    assert parsed.finish_reason == "stop"
    assert parsed.prompt_tokens == 10
    assert parsed.completion_tokens == 5
    assert parsed.reasoning_tokens is None
    assert parsed.cost_usd == 0.0001
    assert parsed.empty is False


def test_parse_response_with_reasoning(fixtures_dir: Path):
    raw = json.loads((fixtures_dir / "openrouter" / "reasoning.json").read_text())
    parsed = parse_response(raw)
    assert parsed.content == "The answer is 42."
    assert parsed.reasoning == "The user asked for the meaning of life. 42 is the canonical answer."
    assert parsed.reasoning_tokens == 120


def test_parse_response_empty_content():
    raw = {
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
    }
    parsed = parse_response(raw)
    assert parsed.content == ""
    assert parsed.empty is True


def test_parse_response_null_content():
    raw = {
        "choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
    }
    parsed = parse_response(raw)
    assert parsed.content == ""
    assert parsed.empty is True
