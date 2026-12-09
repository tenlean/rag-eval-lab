"""Claude through the Anthropic API (R11.1).

The answer's JSON shape is enforced with structured outputs
(`output_config.format`). With `anthropic.fallbacks` on, a request Claude's
safety classifiers decline is retried server-side on a model Anthropic picks;
the record then names the model that actually answered. The cost is the token
counts times the prices in rag.toml (R11.3), summed per model when a fallback
ran.

Current Claude models reject a temperature and have no seed, so this provider
never sends them and reports the model's default sampling.
"""

import os
import time
from collections.abc import Callable

import anthropic
from anthropic.types.beta import (
    BetaFallbackMessageIterationUsage,
    BetaMessage,
    BetaMessageIterationUsage,
    BetaUsage,
)

from rag_eval_lab.config import AnthropicSettings, GenerationSettings, ProviderName, Sampling
from rag_eval_lab.providers.base import (
    ChatResponse,
    GpuPlacement,
    JsonSchema,
    ModelCall,
    ModelRefusedError,
    ProviderError,
    ProviderUnavailableError,
    cost_usd,
)

API_KEY_VARIABLE = "ANTHROPIC_API_KEY"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

TokenUsage = BetaUsage | BetaMessageIterationUsage | BetaFallbackMessageIterationUsage
"""The whole call's usage, or one model's share of it when a fallback ran."""


class AnthropicChatModel:
    def __init__(
        self,
        settings: AnthropicSettings,
        generation: GenerationSettings,
        client: anthropic.Anthropic | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._generation = generation
        self._client = client or _create_client(generation.timeout_seconds)
        self._clock = clock

    @property
    def provider(self) -> ProviderName:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._settings.model

    @property
    def sampling(self) -> Sampling:
        return Sampling()

    def complete(self, system: str, user: str, schema: JsonSchema) -> ChatResponse:
        fallbacks = self._settings.fallbacks
        start = self._clock()
        try:
            message = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self._generation.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": self._settings.effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
                fallbacks="default" if fallbacks else anthropic.omit,
                betas=[FALLBACK_BETA] if fallbacks else anthropic.omit,
            )
        except anthropic.APIError as error:
            raise _explain(error, self.model) from error
        latency_ms = (self._clock() - start) * 1000

        if message.stop_reason == "refusal":
            category = message.stop_details.category if message.stop_details else None
            raise ModelRefusedError(
                f"{message.model} declined to answer (category: {category or 'unspecified'})."
            )
        if message.stop_reason == "max_tokens":
            raise ProviderError(
                f"The answer was cut off at generation.max_tokens "
                f"({self._generation.max_tokens}). Raise it in rag.toml."
            )
        return ChatResponse(text=_text_of(message), call=self._record(message, latency_ms))

    def reset(self) -> None:
        """Nothing to do: Claude models take no temperature or seed, so their replies
        vary between runs whatever state the API is in."""

    def placement(self) -> GpuPlacement | None:
        """Claude runs on Anthropic's servers, not this machine's GPU."""
        return None

    def _record(self, message: BetaMessage, latency_ms: float) -> ModelCall:
        usage = message.usage
        return ModelCall(
            provider=self.provider,
            model=self.model,
            served_by=message.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
            latency_ms=latency_ms,
            cost_usd=self._cost(message.model, usage),
        )

    def _cost(self, served_by: str, usage: BetaUsage) -> float | None:
        """Each model's tokens at that model's prices. Unknown if any model has no price."""
        parts: list[tuple[str, TokenUsage]] = [
            (iteration.model or self.model, iteration)
            for iteration in usage.iterations or []
            if isinstance(iteration, BetaMessageIterationUsage | BetaFallbackMessageIterationUsage)
        ]
        costs = [
            cost_usd(
                self._settings.prices.get(model),
                part.input_tokens,
                part.output_tokens,
                part.cache_read_input_tokens or 0,
                part.cache_creation_input_tokens or 0,
            )
            for model, part in parts or [(served_by, usage)]
        ]
        return None if any(cost is None for cost in costs) else sum(c or 0.0 for c in costs)


def _create_client(timeout_seconds: float) -> anthropic.Anthropic:
    """The SDK would only fail at the first request, with a cryptic message, so the
    key is checked here (R11.5)."""
    if not os.environ.get(API_KEY_VARIABLE):
        raise ProviderUnavailableError(
            f"{API_KEY_VARIABLE} isn't set. Create a key at https://platform.claude.com, "
            f"then `export {API_KEY_VARIABLE}=...` (see .env.example), "
            "or use the free local model with --provider ollama."
        )
    return anthropic.Anthropic(timeout=timeout_seconds)


def _text_of(message: BetaMessage) -> str:
    """The reply text. Thinking and fallback blocks are skipped."""
    return "".join(block.text for block in message.content if block.type == "text")


def _explain(error: anthropic.APIError, model: str) -> ProviderError:
    """Turn an SDK error into a message that says what to do. Most specific first."""
    if isinstance(error, anthropic.AuthenticationError):
        return ProviderUnavailableError(
            f"The Anthropic API rejected the key in {API_KEY_VARIABLE}. "
            "Check that it's complete and hasn't been revoked."
        )
    if isinstance(error, anthropic.NotFoundError):
        return ProviderUnavailableError(
            f"The Anthropic API has no model {model!r}. Check anthropic.model in rag.toml."
        )
    if isinstance(error, anthropic.RateLimitError):
        return ProviderError("Rate-limited by the Anthropic API, even after retrying. Try later.")
    if isinstance(error, anthropic.APITimeoutError):
        return ProviderError(
            "The Anthropic API didn't answer in time. Raise generation.timeout_seconds."
        )
    if isinstance(error, anthropic.APIConnectionError):
        return ProviderError("Couldn't reach the Anthropic API. Check your network connection.")
    if isinstance(error, anthropic.APIStatusError):
        return ProviderError(f"The Anthropic API returned {error.status_code}: {error.message}")
    return ProviderError(f"The Anthropic API call failed: {error}")
