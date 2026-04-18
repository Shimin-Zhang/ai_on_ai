import json
from pathlib import Path

import httpx
import pytest
import respx
from openai import AsyncOpenAI

from bench.client import ModelResult, TurnMetadata, build_request, parse_response, run_model
from bench.config import ModelConfig
from bench.conversation import Conversation, Message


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


def _make_client() -> AsyncOpenAI:
    # max_retries=0 so our retry logic (not the SDK's) is what gets tested.
    return AsyncOpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
    )


@respx.mock
async def test_run_model_happy_path(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result: ModelResult = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
    )
    assert route.called
    assert result.error is None
    assert len(result.messages) == 2  # user + assistant
    assert result.messages[1].content == "Hello!"
    assert len(result.turns) == 1
    assert result.turns[0].prompt_tokens == 10
    assert result.totals["prompt_tokens"] == 10
    assert result.totals["completion_tokens"] == 5
    assert result.totals["cost_usd"] == pytest.approx(0.0001)


@respx.mock
async def test_run_model_multi_turn(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )
    conv = Conversation(messages=(
        Message(role="user", content="First"),
        Message(role="user", content="Second"),
    ))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
    )
    roles = [m.role for m in result.messages]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert len(result.turns) == 2


@respx.mock
async def test_run_model_retries_on_429(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(429, json={"error": "rate limited"}),
            httpx.Response(200, json=body),
        ]
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,  # no real sleep in tests
    )
    assert route.call_count == 2
    assert result.error is None


@respx.mock
async def test_run_model_does_not_retry_on_401(fixtures_dir: Path):
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": "unauthorized"})
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert route.call_count == 1
    assert result.error is not None
    assert "401" in result.error or "unauthorized" in result.error.lower()


@respx.mock
async def test_run_model_partial_failure_preserves_completed_turns(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=body),  # turn 1 succeeds
            httpx.Response(500, json={"error": "srv err"}),
            httpx.Response(500, json={"error": "srv err"}),
            httpx.Response(500, json={"error": "srv err"}),
        ]
    )
    conv = Conversation(messages=(
        Message(role="user", content="First"),
        Message(role="user", content="Second"),
    ))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert result.error is not None
    roles = [m.role for m in result.messages]
    assert roles == ["user", "assistant", "user"]
    assert len(result.turns) == 1


@respx.mock
async def test_run_model_exhausts_retries_on_persistent_429(fixtures_dir: Path):
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": "rate limited"})
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert route.call_count == 3
    assert result.error is not None


@respx.mock
async def test_run_model_reasoning_effort_is_sent_as_extra_body(fixtures_dir: Path):
    """Reasoning param must be routed through extra_body, not kwargs."""
    body = json.loads((fixtures_dir / "openrouter" / "reasoning.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(reasoning_effort="high"),
        conversation=conv,
        retries=3,
    )
    assert route.called
    assert result.error is None
    # Verify the request body actually contained "reasoning" at the top level
    sent_body = json.loads(route.calls.last.request.content)
    assert "reasoning" in sent_body
    assert sent_body["reasoning"] == {"effort": "high"}
    # And the parsed response should carry reasoning through to the message
    assistant = result.messages[-1]
    assert assistant.role == "assistant"
    assert assistant.reasoning is not None
    assert len(assistant.reasoning) > 0
    # Reasoning tokens should be captured in turn metadata
    assert result.turns[0].reasoning_tokens == 120


@respx.mock
async def test_run_model_retries_on_timeout():
    """httpx timeouts get wrapped by SDK into APITimeoutError — retry loop must catch."""
    body_success = {
        "id": "g",
        "model": "test/model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=[
            httpx.ReadTimeout("too slow"),
            httpx.Response(200, json=body_success),
        ]
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert route.call_count == 2
    assert result.error is None


@respx.mock
async def test_run_model_exhausts_retries_on_persistent_timeout():
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("too slow")
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert route.call_count == 3
    assert result.error is not None
