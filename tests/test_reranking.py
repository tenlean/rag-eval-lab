"""Tests for the cross-encoder reranker (R5.1)."""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from fakes import FakeEmbedder, FakeReranker
from helpers import make_settings

from rag_eval_lab import loading
from rag_eval_lab.config import ComputeSettings, ConfigError, RerankSettings, load_settings
from rag_eval_lab.loading import ModelLoader
from rag_eval_lab.reranking import CrossEncoderReranker, RerankError, create_reranker

MODEL = "some/reranker"


class StubCrossEncoder:
    """Stands in for sentence_transformers.CrossEncoder and records each call."""

    created: ClassVar[list["StubCrossEncoder"]] = []

    def __init__(self, name: str, device: str = "cpu", local_files_only: bool = False) -> None:
        self.name = name
        self.device = device
        self.local_files_only = local_files_only
        self.calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []
        StubCrossEncoder.created.append(self)

    def predict(self, pairs: list[tuple[str, str]], **options: Any) -> np.ndarray[Any, Any]:
        self.calls.append((pairs, options))
        return np.arange(len(pairs), dtype=np.float32)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> type[StubCrossEncoder]:
    import sentence_transformers

    StubCrossEncoder.created = []
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", StubCrossEncoder)
    return StubCrossEncoder


def test_scores_each_query_text_pair_in_batches(stub: type[StubCrossEncoder]) -> None:
    """R5.1: the cross-encoder reads the query and each candidate together."""
    reranker = CrossEncoderReranker(MODEL, batch_size=8, device="cuda")

    scores = reranker.score("how to clear the cache", ["text a", "text b"])

    model = stub.created[0]
    pairs, options = model.calls[0]
    assert pairs == [("how to clear the cache", "text a"), ("how to clear the cache", "text b")]
    assert options["batch_size"] == 8
    assert scores == [0.0, 1.0]
    assert all(isinstance(score, float) for score in scores)
    assert (model.name, model.device) == (MODEL, "cuda")
    assert reranker.device == "cuda"


def test_no_texts_means_no_model_call(stub: type[StubCrossEncoder]) -> None:
    reranker = CrossEncoderReranker(MODEL, batch_size=8)

    assert reranker.score("query", []) == []
    assert stub.created[0].calls == []


def test_model_is_loaded_from_the_cache_first(stub: type[StubCrossEncoder]) -> None:
    CrossEncoderReranker(MODEL, batch_size=8)

    assert [model.local_files_only for model in stub.created] == [True]


def test_unloadable_model_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    def fail(name: str, device: str = "cpu", local_files_only: bool = False) -> None:
        raise OSError("not on the Hub")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", fail)

    with pytest.raises(RerankError, match="Could not load reranker model 'some/reranker'"):
        CrossEncoderReranker(MODEL, batch_size=8)


def test_factory_needs_a_configured_model() -> None:
    with pytest.raises(RerankError, match=r"set rerank\.model"):
        create_reranker(RerankSettings())


def test_enabling_reranking_without_a_model_is_rejected() -> None:
    """The model name lives only in rag.toml, never as a default in code."""
    with pytest.raises(ValueError, match=r"no rerank\.model"):
        RerankSettings(enabled=True)


def test_candidates_must_cover_every_k(tmp_path: Path) -> None:
    """R5.1: the reranker returns the top k of N candidates, so N >= every k used."""
    config = tmp_path / "rag.toml"
    config.write_text(
        '[embedding]\nmodel = "m"\n[rerank]\nmodel = "r"\ncandidates = 8\n', encoding="utf-8"
    )

    with pytest.raises(ConfigError, match=r"rerank.candidates \(8\) must be at least 10"):
        load_settings(config)


def test_loader_builds_the_reranker_once_and_reports_its_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(loading, "create_reranker", lambda settings, device: FakeReranker())
    monkeypatch.setattr(loading, "create_embedder", lambda settings, device: FakeEmbedder())
    settings = make_settings(tmp_path).model_copy(update={"compute": ComputeSettings(device="cpu")})
    models = ModelLoader(settings)

    assert models.reranker() is models.reranker()
    assert models.devices() == {"reranker": "cpu"}


@pytest.mark.model
def test_real_reranker_prefers_the_relevant_passage() -> None:
    """Opt-in: `uv run pytest -m model` (downloads the reranker on first run)."""
    settings = load_settings()
    reranker = create_reranker(settings.rerank)

    relevant, unrelated = reranker.score(
        "How do I clear uv's cache?",
        [
            "uv cache clean removes all cache entries from the cache directory.",
            "The cafeteria serves soup on Fridays.",
        ],
    )

    assert relevant > unrelated
