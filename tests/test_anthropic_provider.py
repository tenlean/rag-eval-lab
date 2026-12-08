"""Tests for the Claude provider (R11.1, R11.3, R11.5), with a fake Anthropic client.

No test calls the real API: the client is replaced by a stand-in that returns
real SDK response objects or raises real SDK errors.
"""

from itertools import count
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from rag_eval_lab.config import AnthropicSettings, GenerationSettings, TokenPrices
from rag_eval_lab.providers.anthropic_provider import FALLBACK_BETA, AnthropicChatModel
from rag_eval_lab.providers.base import (
    ModelRefusedError,
    ProviderError,
    ProviderUnavailableError,
)

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}
SONNET_PRICES = TokenPrices(input=2.0, output=10.0, cache_write=2.5, cache_read=0.2)
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


class FakeMessages:
    def __init__(self, reply: BetaMessage | None, error: Exception | None) -> None:
        self.reply = reply
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> BetaMessage:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        assert self.reply is not None
        return self.reply


class FakeAnthropicClient:
    """Mimics `client.beta.messages.create`, the only method the provider uses."""

    def __init__(self, reply: BetaMessage | None = None, error: Exception | None = None) -> None:
        self.messages = FakeMessages(reply or message(), error)

    @property
    def beta(self) -> "FakeAnthropicClient":
        return self


def message(
    text: str = '{"answer": "hi"}',
    model: str = "claude-sonnet-5-5",
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    stop_details: dict[str, Any] | None = None,
) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": text},
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": usage
            or {
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_input_tokens": 500,
                "cache_creation_input_tokens": 100,
            },
        }
    )


def iteration(kind: str, model: str, input_tokens: int, output_tokens: int) -> dict[str, Any]:
    """One model's share of a call's usage."""
    return {
        "type": kind,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


SONNET_DECLINED_OPUS_ANSWERED = {
    "input_tokens": 3000,
    "output_tokens": 300,
    "iterations": [
        iteration("message", "claude-sonnet-5-5", 1000, 0),
        iteration("fallback_message", "claude-opus-5", 2000, 300),
    ],
}


def make_model(
    client: FakeAnthropicClient,
    fallbacks: bool = True,
    prices: dict[str, TokenPrices] | None = None,
) -> AnthropicChatModel:
    clock = count(start=0.0, step=1.5)
    return AnthropicChatModel(
        AnthropicSettings(
            model="claude-sonnet-5-5",
            effort="low",
            fallbacks=fallbacks,
            prices={"claude-sonnet-5-5": SONNET_PRICES} if prices is None else prices,
        ),
        GenerationSettings(max_tokens=2000),
        client=client,  # type: ignore[arg-type]
        clock=lambda: next(clock),
    )


def test_complete_sends_prompts_schema_effort_and_fallbacks() -> None:
    """R11.1: one request with the system prompt, the question, the JSON schema
    (structured outputs) and the configured effort, opted into refusal fallbacks."""
    client = FakeAnthropicClient()

    make_model(client).complete("system text", "user text", SCHEMA)

    [request] = client.messages.requests
    assert request["model"] == "claude-sonnet-5-5"
    assert request["max_tokens"] == 2000
    assert request["system"] == "system text"
    assert request["messages"] == [{"role": "user", "content": "user text"}]
    assert request["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    assert request["fallbacks"] == "default"
    assert request["betas"] == [FALLBACK_BETA]


def test_fallbacks_can_be_switched_off() -> None:
    client = FakeAnthropicClient()

    make_model(client, fallbacks=False).complete("s", "u", SCHEMA)

    [request] = client.messages.requests
    assert request["fallbacks"] is anthropic.omit
    assert request["betas"] is anthropic.omit


def test_complete_returns_text_and_records_tokens_latency_and_cost() -> None:
    """R11.3: tokens from the response's usage, cost from the configured prices.
    Thinking blocks are left out of the text."""
    response = make_model(FakeAnthropicClient()).complete("s", "u", SCHEMA)

    assert response.text == '{"answer": "hi"}'
    call = response.call
    assert (call.provider, call.model, call.served_by) == (
        "anthropic",
        "claude-sonnet-5-5",
        "claude-sonnet-5-5",
    )
    assert (call.input_tokens, call.output_tokens) == (1000, 200)
    assert (call.cache_read_tokens, call.cache_write_tokens) == (500, 100)
    assert call.latency_ms == 1500.0
    # (1000 * 2.0 + 200 * 10.0 + 500 * 0.2 + 100 * 2.5) / 1e6
    assert call.cost_usd == pytest.approx(0.00435)


def test_cost_is_unknown_without_prices() -> None:
    """R11.3: a model with no configured price gets no cost, rather than $0."""
    response = make_model(FakeAnthropicClient(), prices={}).complete("s", "u", SCHEMA)

    assert response.call.cost_usd is None


def test_fallback_records_serving_model_and_prices_each_model_separately() -> None:
    """When a fallback answered, `served_by` names it and each model's tokens are
    charged at that model's prices."""
    reply = message(
        model="claude-opus-5",
        usage=SONNET_DECLINED_OPUS_ANSWERED,
    )
    prices = {
        "claude-sonnet-5-5": SONNET_PRICES,
        "claude-opus-5": TokenPrices(input=5.0, output=25.0, cache_write=6.25, cache_read=0.5),
    }

    call = make_model(FakeAnthropicClient(reply), prices=prices).complete("s", "u", SCHEMA).call

    assert call.model == "claude-sonnet-5-5"
    assert call.served_by == "claude-opus-5"
    # Sonnet: 1000 * 2.0; Opus: 2000 * 5.0 + 300 * 25.0
    assert call.cost_usd == pytest.approx((2000 + 10000 + 7500) / 1e6)


def test_fallback_to_a_model_without_prices_has_unknown_cost() -> None:
    reply = message(
        model="claude-opus-5",
        usage=SONNET_DECLINED_OPUS_ANSWERED,
    )

    call = make_model(FakeAnthropicClient(reply)).complete("s", "u", SCHEMA).call

    assert call.cost_usd is None


def test_refusal_is_an_error_naming_the_category() -> None:
    reply = message(
        text="",
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": None},
    )

    with pytest.raises(ModelRefusedError, match="cyber"):
        make_model(FakeAnthropicClient(reply)).complete("s", "u", SCHEMA)


def test_answer_cut_off_by_max_tokens_is_an_error() -> None:
    reply = message(text='{"answer": "and th', stop_reason="max_tokens")

    with pytest.raises(ProviderError, match="max_tokens"):
        make_model(FakeAnthropicClient(reply)).complete("s", "u", SCHEMA)


def test_missing_api_key_explains_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """R11.5: the first thing a user without a key sees is how to get one or avoid needing it."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ProviderUnavailableError) as error:
        AnthropicChatModel(AnthropicSettings(model="claude-sonnet-5-5"), GenerationSettings())

    message_text = str(error.value)
    assert "ANTHROPIC_API_KEY isn't set" in message_text
    assert "export ANTHROPIC_API_KEY" in message_text
    assert "--provider ollama" in message_text


def status_error(error_class: type[anthropic.APIStatusError], status: int) -> Exception:
    return error_class("error", response=httpx2.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    ("error", "expected_type", "expected_text"),
    [
        (status_error(anthropic.AuthenticationError, 401), ProviderUnavailableError,
         "rejected the key"),
        (status_error(anthropic.NotFoundError, 404), ProviderUnavailableError,
         "no model 'claude-sonnet-5-5'"),
        (status_error(anthropic.RateLimitError, 429), ProviderError, "Rate-limited"),
        (status_error(anthropic.InternalServerError, 500), ProviderError, "returned 500"),
        (anthropic.APITimeoutError(REQUEST), ProviderError, "timeout_seconds"),
        (anthropic.APIConnectionError(request=REQUEST), ProviderError, "Couldn't reach"),
    ],
)  # fmt: skip
def test_api_errors_become_clear_messages(
    error: Exception, expected_type: type[ProviderError], expected_text: str
) -> None:
    """R11.5: each kind of failure says what went wrong and what to do."""
    with pytest.raises(expected_type, match=expected_text):
        make_model(FakeAnthropicClient(error=error)).complete("s", "u", SCHEMA)
