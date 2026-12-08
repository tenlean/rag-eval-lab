"""Tests for the embedding backend (R3.1)."""

import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from rag_eval_lab.config import EmbeddingSettings
from rag_eval_lab.embedding import (
    EmbeddingError,
    SentenceTransformerEmbedder,
    create_embedder,
)

INSTRUCTION = "Represent this sentence for searching relevant passages: "


class StubModel:
    """Stands in for sentence_transformers.SentenceTransformer and records each call."""

    def __init__(self, name: str, device: str = "cpu", local_files_only: bool = False) -> None:
        self.name = name
        self.device = device
        self.local_files_only = local_files_only
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def get_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: list[str], **options: Any) -> np.ndarray[Any, Any]:
        self.calls.append((texts, options))
        return np.ones((len(texts), 3), dtype=np.float64)


@pytest.fixture
def stub_model(monkeypatch: pytest.MonkeyPatch) -> list[StubModel]:
    """Replace the real model class; returns the list of models created."""
    import sentence_transformers

    created: list[StubModel] = []

    def make_model(name: str, device: str = "cpu", local_files_only: bool = False) -> StubModel:
        model = StubModel(name, device, local_files_only)
        created.append(model)
        return model

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", make_model)
    return created


def make_settings(**overrides: Any) -> EmbeddingSettings:
    values: dict[str, Any] = {"model": "some/model", "batch_size": 8}
    return EmbeddingSettings(**(values | overrides))


def test_documents_are_embedded_in_batches_without_the_query_instruction(
    stub_model: list[StubModel],
) -> None:
    """R3.1: documents go to the model with the configured batch size, normalized."""
    embedder = SentenceTransformerEmbedder(make_settings(query_instruction=INSTRUCTION))

    vectors = embedder.embed_documents(["one", "two"])

    texts, options = stub_model[0].calls[0]
    assert texts == ["one", "two"]
    assert options["batch_size"] == 8
    assert options["normalize_embeddings"] is True
    assert options["prompt"] is None
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32


def test_queries_get_the_configured_instruction(stub_model: list[StubModel]) -> None:
    embedder = SentenceTransformerEmbedder(make_settings(query_instruction=INSTRUCTION))

    vector = embedder.embed_query("how do I install it?")

    texts, options = stub_model[0].calls[0]
    assert texts == ["how do I install it?"]
    assert options["prompt"] == INSTRUCTION
    assert vector.shape == (3,)


def test_model_name_and_dimension_are_reported(stub_model: list[StubModel]) -> None:
    """R3.2 depends on these to label the index."""
    embedder = SentenceTransformerEmbedder(make_settings())

    assert embedder.model_name == "some/model"
    assert embedder.dimension == 3
    assert stub_model[0].name == "some/model"


def test_empty_document_list_does_not_call_the_model(stub_model: list[StubModel]) -> None:
    embedder = SentenceTransformerEmbedder(make_settings())

    assert embedder.embed_documents([]).shape == (0, 3)
    assert stub_model[0].calls == []


def test_unloadable_model_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    def fail(name: str, device: str = "cpu", local_files_only: bool = False) -> None:
        raise OSError("not found on the Hub")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", fail)

    with pytest.raises(EmbeddingError, match="Could not load embedding model 'some/model'"):
        SentenceTransformerEmbedder(make_settings())


def test_cached_model_is_loaded_without_contacting_the_hub(
    stub_model: list[StubModel],
) -> None:
    """Once downloaded, the model loads from the local cache: no network needed."""
    SentenceTransformerEmbedder(make_settings())

    assert [model.local_files_only for model in stub_model] == [True]


def test_model_missing_from_cache_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    attempts: list[bool] = []

    def cache_miss_then_download(
        name: str, device: str = "cpu", local_files_only: bool = False
    ) -> StubModel:
        attempts.append(local_files_only)
        if local_files_only:
            raise OSError("not in the local cache")
        return StubModel(name)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", cache_miss_then_download)

    SentenceTransformerEmbedder(make_settings())

    assert attempts == [True, False]


def test_model_is_loaded_on_the_requested_device(stub_model: list[StubModel]) -> None:
    embedder = SentenceTransformerEmbedder(make_settings(), device="cuda")

    assert stub_model[0].device == "cuda"
    assert embedder.device == "cuda"


def test_factory_builds_the_configured_backend(stub_model: list[StubModel]) -> None:
    assert isinstance(create_embedder(make_settings()), SentenceTransformerEmbedder)


def test_importing_the_cli_does_not_load_pytorch() -> None:
    """Commands that never embed should not pay PyTorch's start-up cost."""
    code = "import sys, rag_eval_lab.cli; print('torch' in sys.modules)"

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "False"


@pytest.mark.model
def test_real_model_puts_related_texts_closer() -> None:
    """Opt-in smoke test: `uv run pytest -m model` (downloads the model on first run)."""
    from rag_eval_lab.config import load_settings

    embedder = create_embedder(load_settings().embedding)

    documents = embedder.embed_documents(
        ["Install the widget with pip.", "The cafeteria serves soup on Fridays."]
    )
    query = embedder.embed_query("How do I install the widget?")

    assert documents.shape == (2, embedder.dimension)
    assert np.allclose(np.linalg.norm(documents, axis=1), 1.0, atol=1e-5)
    assert query @ documents[0] > query @ documents[1]
