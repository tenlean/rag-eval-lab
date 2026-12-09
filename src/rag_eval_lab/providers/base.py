"""The one interface every model provider implements (R11.1).

The rest of the system asks a `ChatModel` for a completion and gets back the
text plus a `ModelCall` record of what it cost. Only the provider modules in
this package import a provider SDK, so swapping provider is a config change
(R11.2), and tests replace the whole thing with a fake.
"""

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.config import ProviderName, Sampling, TokenPrices

JsonSchema = dict[str, Any]


class ProviderError(Exception):
    """A model call failed. The message says what happened and what to do."""


class ProviderUnavailableError(ProviderError):
    """The selected provider isn't set up: no API key, Ollama not running, or the
    model not pulled (R11.5)."""


class ModelRefusedError(ProviderError):
    """The model declined to answer for safety reasons."""


class ModelCall(BaseModel):
    """What one model call used and cost (R6.4, R11.3)."""

    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    model: str
    """The model that was asked."""
    served_by: str
    """The model that actually answered. Differs from `model` only when Claude's
    refusal fallback handed the request to another model."""
    input_tokens: int
    output_tokens: int
    """Includes any thinking tokens, which are billed as output."""
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float
    cost_usd: float | None
    """None when the price of `served_by` isn't configured: unknown, not free."""


class GpuPlacement(BaseModel):
    """How much of a local model was in GPU memory; the rest ran on the CPU.

    Ollama fits as many layers on the GPU as free memory allows when it loads a
    model, and a different split changes the arithmetic slightly, so two runs
    can differ for that reason alone. Ollama doesn't report the layer count, but
    the share in GPU memory changes whenever it does.
    """

    model_config = ConfigDict(frozen=True)

    size_bytes: int
    gpu_bytes: int

    @property
    def share(self) -> float:
        return self.gpu_bytes / self.size_bytes if self.size_bytes else 0.0


class ChatResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    call: ModelCall


class ChatModel(Protocol):
    """A model that follows a system prompt and replies with JSON matching a schema."""

    @property
    def provider(self) -> ProviderName: ...

    @property
    def model(self) -> str: ...

    @property
    def sampling(self) -> Sampling:
        """The temperature and seed the model actually uses; None where it keeps its default."""
        ...

    def complete(self, system: str, user: str, schema: JsonSchema) -> ChatResponse:
        """Raises ProviderError (or a subclass) if the call fails."""
        ...

    def reset(self) -> None:
        """Drop anything earlier requests left behind that could change later replies,
        so a run starts from the same state every time."""
        ...

    def placement(self) -> GpuPlacement | None:
        """How much of the model is in GPU memory right now; None for a model that
        doesn't run on this machine, or isn't loaded."""
        ...


def cost_usd(
    prices: TokenPrices | None,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float | None:
    """Tokens times the configured price per million, or None without prices."""
    if prices is None:
        return None
    return (
        input_tokens * prices.input
        + output_tokens * prices.output
        + cache_read_tokens * prices.cache_read
        + cache_write_tokens * prices.cache_write
    ) / 1_000_000
