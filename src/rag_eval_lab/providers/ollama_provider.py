"""A local model served by Ollama (R11.1).

Ollama runs models on this machine, so calls are free: the cost is recorded as
zero (R11.3). The answer's JSON shape is enforced by passing the schema as
Ollama's `format`, which constrains what the model can generate.
"""

import os
import time
from collections.abc import Callable

import httpx
import ollama

from rag_eval_lab.config import GenerationSettings, OllamaSettings, ProviderName
from rag_eval_lab.providers.base import (
    ChatResponse,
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
        client: ollama.Client | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._generation = generation
        self._host = os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
        self._client = client or ollama.Client(host=self._host, timeout=generation.timeout_seconds)
        self._clock = clock

    @property
    def provider(self) -> ProviderName:
        return "ollama"

    @property
    def model(self) -> str:
        return self._settings.model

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
                options={
                    "num_ctx": self._settings.context_tokens,
                    "num_predict": self._generation.max_tokens,
                },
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
