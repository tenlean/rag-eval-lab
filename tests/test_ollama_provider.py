"""Tests for the Ollama provider (R11.1, R11.3, R11.5), with a fake Ollama client."""

from itertools import count
from typing import Any

import httpx
import ollama
import pytest

from rag_eval_lab.config import GenerationSettings, OllamaSettings, Sampling
from rag_eval_lab.providers.base import GpuPlacement, ProviderError, ProviderUnavailableError
from rag_eval_lab.providers.ollama_provider import OllamaChatModel

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


class FakeOllamaClient:
    """Records each chat request and replies with a canned response, or raises."""

    def __init__(
        self,
        response: ollama.ChatResponse | None = None,
        error: Exception | None = None,
        loaded: list[ollama.ProcessResponse.Model] | None = None,
    ) -> None:
        self.response = response or reply('{"answer": "hi"}')
        self.error = error
        self.loaded = loaded or []
        self.requests: list[dict[str, Any]] = []
        self.unloads: list[dict[str, Any]] = []

    def ps(self) -> ollama.ProcessResponse:
        if self.error is not None:
            raise self.error
        return ollama.ProcessResponse(models=self.loaded)

    def generate(self, **request: Any) -> None:
        if self.error is not None:
            raise self.error
        self.unloads.append(request)

    def chat(self, **request: Any) -> ollama.ChatResponse:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.response


def reply(content: str, done_reason: str = "stop") -> ollama.ChatResponse:
    return ollama.ChatResponse(
        message=ollama.Message(role="assistant", content=content),
        prompt_eval_count=120,
        eval_count=30,
        done=True,
        done_reason=done_reason,
    )


def make_model(
    client: FakeOllamaClient, think: bool = False, sampling: Sampling | None = None
) -> OllamaChatModel:
    clock = count(start=0.0, step=0.25)  # each call to the clock advances 250 ms
    return OllamaChatModel(
        OllamaSettings(model="qwen3:8b", think=think, context_tokens=4096),
        GenerationSettings(max_tokens=500),
        sampling,
        client=client,  # type: ignore[arg-type]
        clock=lambda: next(clock),
    )


def test_complete_sends_prompts_schema_and_limits() -> None:
    """R11.1: the request carries both prompts, the JSON schema and the configured limits."""
    client = FakeOllamaClient()

    make_model(client, think=True).complete("system text", "user text", SCHEMA)

    [request] = client.requests
    assert request["model"] == "qwen3:8b"
    assert request["messages"] == [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": "user text"},
    ]
    assert request["format"] == SCHEMA
    assert request["think"] is True
    assert request["options"] == {"num_ctx": 4096, "num_predict": 500}


def test_complete_sends_the_temperature_and_seed_when_set() -> None:
    """R8.4: eval fixes the temperature and seed, so a rerun gives the same reply."""
    client = FakeOllamaClient()
    model = make_model(client, sampling=Sampling(temperature=0.0, seed=42))

    model.complete("s", "u", SCHEMA)

    [request] = client.requests
    assert request["options"] == {
        "num_ctx": 4096,
        "num_predict": 500,
        "temperature": 0.0,
        "seed": 42,
    }
    assert model.sampling == Sampling(temperature=0.0, seed=42)


def test_complete_leaves_the_models_sampling_defaults_when_unset() -> None:
    client = FakeOllamaClient()
    model = make_model(client)

    model.complete("s", "u", SCHEMA)

    [request] = client.requests
    assert "temperature" not in request["options"]
    assert "seed" not in request["options"]
    assert model.sampling == Sampling()


def test_reset_unloads_the_model_to_empty_the_prompt_cache() -> None:
    """R8.4: Ollama reuses cached prompts, which can change a reply even at temperature 0,
    so eval unloads the model before a run."""
    client = FakeOllamaClient()

    make_model(client).reset()

    assert client.unloads == [{"model": "qwen3:8b", "keep_alive": 0}]


def test_reset_leaves_an_unreachable_server_for_the_next_request_to_report() -> None:
    client = FakeOllamaClient(error=ConnectionError("refused"))

    make_model(client).reset()

    with pytest.raises(ProviderUnavailableError, match="isn't running"):
        make_model(client).complete("s", "u", SCHEMA)


def loaded_model(name: str, size: int, size_vram: int) -> ollama.ProcessResponse.Model:
    return ollama.ProcessResponse.Model(model=name, name=name, size=size, size_vram=size_vram)


def test_placement_reports_how_much_of_the_model_is_in_gpu_memory() -> None:
    """A different GPU/CPU split can change replies, so eval records it (decision 016)."""
    client = FakeOllamaClient(
        loaded=[loaded_model("llama3.1:8b", 6_000, 6_000), loaded_model("qwen3:8b", 8_000, 6_000)]
    )

    placement = make_model(client).placement()

    assert placement == GpuPlacement(size_bytes=8_000, gpu_bytes=6_000)
    assert placement is not None and placement.share == 0.75


def test_placement_is_unknown_when_the_model_is_not_loaded_or_ollama_is_down() -> None:
    assert make_model(FakeOllamaClient(loaded=[])).placement() is None
    assert make_model(FakeOllamaClient(error=ConnectionError("refused"))).placement() is None


def test_complete_records_tokens_latency_and_zero_cost() -> None:
    """R11.3: a local call records its tokens and latency, and costs nothing."""
    response = make_model(FakeOllamaClient()).complete("s", "u", SCHEMA)

    assert response.text == '{"answer": "hi"}'
    call = response.call
    assert (call.provider, call.model, call.served_by) == ("ollama", "qwen3:8b", "qwen3:8b")
    assert (call.input_tokens, call.output_tokens) == (120, 30)
    assert call.latency_ms == 250.0
    assert call.cost_usd == 0.0


def test_server_not_running_explains_how_to_start_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """R11.5: Ollama not running gives a clear instruction, not a traceback."""
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434")
    client = FakeOllamaClient(error=ConnectionError("Failed to connect to Ollama."))

    with pytest.raises(ProviderUnavailableError, match="ollama serve") as error:
        make_model(client).complete("s", "u", SCHEMA)
    assert "http://gpu-box:11434" in str(error.value)


def test_missing_model_explains_how_to_pull_it() -> None:
    """R11.5: a model that isn't pulled names the command that fixes it."""
    error = ollama.ResponseError('model "qwen3:8b" not found, try pulling it first', 404)

    with pytest.raises(ProviderUnavailableError, match="ollama pull qwen3:8b"):
        make_model(FakeOllamaClient(error=error)).complete("s", "u", SCHEMA)


def test_other_server_errors_are_reported() -> None:
    error = ollama.ResponseError("out of memory", 500)

    with pytest.raises(ProviderError, match="out of memory"):
        make_model(FakeOllamaClient(error=error)).complete("s", "u", SCHEMA)


def test_timeout_is_reported() -> None:
    client = FakeOllamaClient(error=httpx.ReadTimeout("timed out"))

    with pytest.raises(ProviderError, match="timeout_seconds"):
        make_model(client).complete("s", "u", SCHEMA)


def test_answer_cut_off_by_max_tokens_is_an_error() -> None:
    """A truncated reply would be invalid JSON; say why instead."""
    client = FakeOllamaClient(response=reply('{"answer": "and th', done_reason="length"))

    with pytest.raises(ProviderError, match="max_tokens"):
        make_model(client).complete("s", "u", SCHEMA)
