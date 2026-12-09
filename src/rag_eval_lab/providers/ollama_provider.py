"""A local model served by Ollama (R11.1).

Ollama runs models on this machine, so calls are free: the cost is recorded as
zero (R11.3). The answer's JSON shape is enforced by passing the schema as
Ollama's `format`, which constrains what the model can generate. A temperature
and seed, when set, are passed as options, so `eval` can make replies repeatable.

Ollama's server keeps recent prompts in a cache while the model is loaded and
reuses them, which changes the arithmetic slightly and so can change a reply
even at temperature 0. `reset` unloads the model, which empties that cache (see
docs/decisions/016-repeatable-eval-runs.md).
"""

import contextlib
import os
import time
from collections.abc import Callable
from typing import Any

import httpx
import ollama

from rag_eval_lab.config import GenerationSettings, OllamaSettings, ProviderName, Sampling
from rag_eval_lab.providers.base import (
    ChatResponse,
    GpuPlacement,
    JsonSchema,
    ModelCall,
    ProviderError,
    ProviderUnavailableError,
)

DEFAULT_HOST = "http://localhost:11434"


class OllamaChatModel:
    def __init__(
        self,
        settings: OllamaSettings,
        generation: GenerationSettings,
        sampling: Sampling | None = None,
        client: ollama.Client | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._generation = generation
        self._sampling = sampling or Sampling()
        self._host = os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
        self._client = client or ollama.Client(host=self._host, timeout=generation.timeout_seconds)
        self._clock = clock

    @property
    def provider(self) -> ProviderName:
        return "ollama"

    @property
    def model(self) -> str:
        return self._settings.model

    @property
    def sampling(self) -> Sampling:
        return self._sampling

    def complete(self, system: str, user: str, schema: JsonSchema) -> ChatResponse:
        start = self._clock()
        try:
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                format=schema,
                think=self._settings.think,
                options=self._options(),
            )
        except ConnectionError as error:
            raise ProviderUnavailableError(
                f"Ollama isn't running at {self._host}. Start it with `ollama serve` "
                "(or set OLLAMA_HOST if it runs elsewhere), or switch with --provider anthropic."
            ) from error
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise ProviderUnavailableError(
                    f"Ollama doesn't have the model {self.model!r}. "
                    f"Download it with `ollama pull {self.model}`."
                ) from error
            raise ProviderError(f"Ollama returned an error: {error.error}") from error
        except httpx.TimeoutException as error:
            raise ProviderError(
                f"Ollama didn't answer within {self._generation.timeout_seconds:g} seconds. "
                "Raise generation.timeout_seconds, or try a smaller model."
            ) from error
        latency_ms = (self._clock() - start) * 1000

        if response.done_reason == "length":
            raise ProviderError(
                f"The answer was cut off at generation.max_tokens "
                f"({self._generation.max_tokens}). Raise it in rag.toml."
            )
        return ChatResponse(
            text=response.message.content or "",
            call=ModelCall(
                provider=self.provider,
                model=self.model,
                served_by=self.model,
                input_tokens=response.prompt_eval_count or 0,
                output_tokens=response.eval_count or 0,
                latency_ms=latency_ms,
                cost_usd=0.0,
            ),
        )

    def reset(self) -> None:
        """Unload the model, emptying the server's prompt cache; the next request loads
        it again. If Ollama can't be reached, the next request reports why."""
        with contextlib.suppress(ConnectionError, ollama.ResponseError, httpx.TimeoutException):
            self._client.generate(model=self.model, keep_alive=0)

    def placement(self) -> GpuPlacement | None:
        """From Ollama's list of loaded models; None if the model isn't loaded or
        Ollama can't be reached."""
        try:
            loaded = self._client.ps().models
        except (ConnectionError, ollama.ResponseError, httpx.TimeoutException):
            return None
        for model in loaded:
            if model.model == self.model and model.size:
                return GpuPlacement(size_bytes=model.size, gpu_bytes=model.size_vram or 0)
        return None

    def _options(self) -> dict[str, Any]:
        """Context size and output limit, plus the temperature and seed when they're set."""
        options: dict[str, Any] = {
            "num_ctx": self._settings.context_tokens,
            "num_predict": self._generation.max_tokens,
        }
        if self._sampling.temperature is not None:
            options["temperature"] = self._sampling.temperature
        if self._sampling.seed is not None:
            options["seed"] = self._sampling.seed
        return options
