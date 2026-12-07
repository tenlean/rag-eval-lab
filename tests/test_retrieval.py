"""Tests for retrieving chunks for a query (R3.2, R4)."""

from pathlib import Path

import pytest
from fakes import FakeEmbedder
from helpers import make_settings, run_ingest

from rag_eval_lab.config import RetrievalSettings, Settings
from rag_eval_lab.embedding import Embedder
from rag_eval_lab.ingest import CHUNKS_FILENAME
from rag_eval_lab.models import ScoredChunkId
from rag_eval_lab.retrieval import RetrievalError, SearchIndex, reciprocal_rank_fusion
from rag_eval_lab.vector_store import VectorIndexError


@pytest.fixture
def settings(docs_dir: Path, tmp_path: Path) -> Settings:
    """Settings pointing at an index already built from the fixture documents."""
    settings = make_settings(tmp_path / "index")
    run_ingest(docs_dir, settings)
    return settings


def load_index(settings: Settings) -> SearchIndex:
    return SearchIndex.load(settings, lambda: FakeEmbedder(settings.embedding.model))


def test_vector_search_returns_k_ranked_hits(settings: Settings) -> None:
    """R4.1: vector search returns the top-k chunks with scores, best first."""
    result = load_index(settings).retrieve("delete a widget, cannot be undone", "vector", k=3)

    assert result.mode == "vector"
    assert [hit.rank for hit in result.hits] == [1, 2, 3]
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert result.hits[0].chunk.heading_path == ("Widget API", "delete")


def test_k_controls_the_number_of_hits(settings: Settings) -> None:
    """R4.4: k is a parameter, not fixed."""
    index = load_index(settings)

    assert len(index.retrieve("widget", "vector", k=1).hits) == 1
    assert len(index.retrieve("widget", "vector", k=4).hits) == 4


def test_hits_carry_the_full_chunk(settings: Settings) -> None:
    hit = load_index(settings).retrieve("install with pip", "vector", k=1).hits[0]

    assert hit.chunk.id == "guide.md#1"
    assert "pip install widget" in hit.chunk.text


def test_embedder_is_loaded_only_when_a_vector_search_runs(settings: Settings) -> None:
    loads: list[str] = []

    def get_embedder() -> Embedder:
        loads.append("loaded")
        return FakeEmbedder()

    index = SearchIndex.load(settings, get_embedder)
    assert loads == []

    index.retrieve("widget", "vector", k=1)
    index.retrieve("widget again", "vector", k=1)
    assert loads == ["loaded"]


def test_index_built_with_another_model_is_refused(settings: Settings) -> None:
    """R3.2: querying with a different embedding model than the index is an error."""
    other = make_settings(settings.paths.index_dir, model="another-model")

    with pytest.raises(VectorIndexError, match="Run `rag ingest` again"):
        load_index(other)


def test_chunks_and_vectors_out_of_sync_is_an_error(settings: Settings) -> None:
    chunks_file = settings.paths.index_dir / CHUNKS_FILENAME
    lines = chunks_file.read_text().splitlines(keepends=True)
    chunks_file.write_text("".join(lines[1:]))

    with pytest.raises(RetrievalError, match="don't match"):
        load_index(settings)


def test_missing_index_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RetrievalError, match="Run `rag ingest <dir>` first"):
        load_index(make_settings(tmp_path / "empty"))


def test_bm25_search_finds_exact_keywords(settings: Settings) -> None:
    """R4.2: keyword search ranks the chunk containing a rare exact term first."""
    result = load_index(settings).retrieve("WIDGET_HOME", "bm25", k=3)

    assert result.mode == "bm25"
    assert result.hits[0].chunk.heading_path == ("Widget guide", "Configuring")
    assert result.hits[0].score > 0


def test_bm25_search_does_not_load_the_embedding_model(settings: Settings) -> None:
    def must_not_load() -> Embedder:
        pytest.fail("BM25 search must not load the embedding model")

    SearchIndex.load(settings, must_not_load).retrieve("widget", "bm25", k=3)


def test_bm25_indexes_heading_paths(settings: Settings) -> None:
    """With include_heading_path, a heading word finds chunks under that heading."""
    result = load_index(settings).retrieve("Advanced", "bm25", k=1)

    assert result.hits[0].chunk.heading_path[-1] == "Advanced"


def test_rrf_matches_hand_computed_scores() -> None:
    """R4.3: score = sum of 1 / (rrf_k + rank) over the rankings a chunk appears in.

    vector: a, b, c    bm25: c, a, d    rrf_k = 60
    a = 1/61 + 1/62 = 0.032522    c = 1/63 + 1/61 = 0.032266
    b = 1/62        = 0.016129    d = 1/63        = 0.015873
    """
    fused = reciprocal_rank_fusion(
        {
            "vector": [ScoredChunkId("a", 0.9), ScoredChunkId("b", 0.8), ScoredChunkId("c", 0.7)],
            "bm25": [ScoredChunkId("c", 12.0), ScoredChunkId("a", 7.0), ScoredChunkId("d", 1.0)],
        },
        rrf_k=60,
    )

    assert [f.chunk_id for f in fused] == ["a", "c", "b", "d"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1].score == pytest.approx(1 / 63 + 1 / 61)
    assert fused[0].ranks == {"vector": 1, "bm25": 2}
    assert fused[3].ranks == {"bm25": 3}


def test_rrf_ignores_raw_scores() -> None:
    """Only ranks matter: a huge BM25 score doesn't outweigh being first in both lists."""
    fused = reciprocal_rank_fusion(
        {
            "vector": [ScoredChunkId("both", 0.5), ScoredChunkId("bm25-only", 0.1)],
            "bm25": [ScoredChunkId("both", 1.0), ScoredChunkId("vector-only", 999.0)],
        },
        rrf_k=60,
    )

    assert fused[0].chunk_id == "both"


def test_rrf_ties_are_broken_by_chunk_id() -> None:
    fused = reciprocal_rank_fusion(
        {"vector": [ScoredChunkId("b", 1.0)], "bm25": [ScoredChunkId("a", 1.0)]}, rrf_k=60
    )

    assert [f.chunk_id for f in fused] == ["a", "b"]


def test_hybrid_search_records_each_retrievers_rank(settings: Settings) -> None:
    """R4.3: hybrid hits say where each retriever ranked them, for --explain."""
    result = load_index(settings).retrieve("delete a widget, cannot be undone", "hybrid", k=3)

    assert result.mode == "hybrid"
    assert [hit.rank for hit in result.hits] == [1, 2, 3]
    top = result.hits[0]
    assert top.chunk.heading_path == ("Widget API", "delete")
    assert set(top.component_ranks) == {"vector", "bm25"}
    assert top.score == pytest.approx(sum(1 / (60 + r) for r in top.component_ranks.values()))


def test_single_mode_hits_have_no_component_ranks(settings: Settings) -> None:
    hit = load_index(settings).retrieve("widget", "vector", k=1).hits[0]

    assert hit.component_ranks == {}


def test_hybrid_candidates_must_cover_k() -> None:
    with pytest.raises(ValueError, match="hybrid_candidates"):
        RetrievalSettings(k=10, hybrid_candidates=5)
