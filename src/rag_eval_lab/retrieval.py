"""Find the chunks most relevant to a question (R4).

Each retriever returns chunk IDs with scores, best first. Hybrid mode merges
the vector and BM25 rankings with reciprocal rank fusion. `SearchIndex` loads
the saved index, runs the chosen mode, and attaches the full chunk to each
result so it can be shown or passed to a model.
"""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, Protocol

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.bm25 import BM25Index
from rag_eval_lab.config import RetrievalMode, RetrievalSettings, Settings, SingleRetrievalMode
from rag_eval_lab.embedding import Embedder
from rag_eval_lab.indexing import indexed_text
from rag_eval_lab.ingest import CHUNKS_FILENAME, load_chunks
from rag_eval_lab.models import Chunk, ScoredChunkId
from rag_eval_lab.vector_store import NumpyVectorStore, VectorStore


class RetrievalError(Exception):
    """Raised when the index can't be searched, e.g. it is missing or out of sync."""


class Retriever(Protocol):
    """Anything that ranks chunks for a query, best first."""

    def search(self, query: str, k: int) -> list[ScoredChunkId]: ...


class Hit(BaseModel):
    """One retrieved chunk with its position and score."""

    model_config = ConfigDict(frozen=True)

    rank: int
    """1 for the best match."""
    score: float
    """Cosine similarity for vector search, BM25 score for keyword search, RRF
    score for hybrid. Only comparable within one mode."""
    chunk: Chunk
    component_ranks: dict[SingleRetrievalMode, int] = {}
    """Hybrid only: this chunk's rank in each retriever's candidates. A missing
    retriever means it didn't return the chunk at all."""
    retrieval_rank: int | None = None
    """Reranked hits only: the rank the first-stage retriever gave this chunk."""
    retrieval_score: float | None = None
    """Reranked hits only: the first-stage score (`score` is then the reranker's)."""


class RetrievalResult(BaseModel):
    """The chunks retrieved for one query, best first."""

    model_config = ConfigDict(frozen=True)

    query: str
    mode: RetrievalMode
    k: int
    hits: list[Hit]
    reranker: str | None = None
    """The reranking model, if the first-stage results were reranked."""


class Searcher(Protocol):
    """Anything that runs first-stage retrieval for a mode; SearchIndex in practice."""

    def retrieve(self, query: str, mode: RetrievalMode, k: int) -> RetrievalResult: ...


class VectorRetriever:
    """Semantic search: embed the query and find the nearest chunk vectors (R4.1)."""

    def __init__(self, store: VectorStore, get_embedder: Callable[[], Embedder]) -> None:
        self._store = store
        self._get_embedder = get_embedder
        self._embedder: Embedder | None = None

    def search(self, query: str, k: int) -> list[ScoredChunkId]:
        if self._embedder is None:
            self._embedder = self._get_embedder()  # loaded on first use: it's slow
        return self._store.search(self._embedder.embed_query(query), k)


class FusedChunkId(NamedTuple):
    chunk_id: str
    score: float
    ranks: dict[SingleRetrievalMode, int]


def reciprocal_rank_fusion(
    rankings: dict[SingleRetrievalMode, list[ScoredChunkId]], rrf_k: int
) -> list[FusedChunkId]:
    """Merge rankings by summing 1 / (rrf_k + rank) wherever a chunk appears (R4.3).

    Only ranks are used, never the raw scores, because cosine similarities and
    BM25 scores are on different scales. A chunk near the top of both lists
    beats one at the top of only one. Ties are broken by chunk ID.
    """
    scores: dict[str, float] = {}
    ranks: dict[str, dict[SingleRetrievalMode, int]] = {}
    for mode, ranking in rankings.items():
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (rrf_k + rank)
            ranks.setdefault(chunk_id, {})[mode] = rank
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [FusedChunkId(chunk_id, scores[chunk_id], ranks[chunk_id]) for chunk_id in ordered]


class SearchIndex:
    """The saved chunks plus a vector and a BM25 retriever."""

    def __init__(
        self,
        chunks: list[Chunk],
        retrievers: dict[SingleRetrievalMode, Retriever],
        settings: RetrievalSettings,
    ) -> None:
        self._chunks_by_id = {chunk.id: chunk for chunk in chunks}
        self._retrievers = retrievers
        self._settings = settings

    @classmethod
    def load(cls, settings: Settings, get_embedder: Callable[[], Embedder]) -> "SearchIndex":
        """Load the index written by `rag ingest`, refusing one built with another model."""
        index_dir = settings.paths.index_dir
        chunks = _load_chunks_or_fail(index_dir)
        store = NumpyVectorStore.load(index_dir)
        store.require_model(settings.embedding.model)
        if store.chunk_ids != [chunk.id for chunk in chunks]:
            raise RetrievalError(
                f"The vectors in {index_dir} don't match its chunks. Run `rag ingest` again."
            )
        keyword_index = BM25Index(
            [(chunk.id, indexed_text(chunk, settings.indexing)) for chunk in chunks],
            k1=settings.retrieval.bm25_k1,
            b=settings.retrieval.bm25_b,
        )
        retrievers: dict[SingleRetrievalMode, Retriever] = {
            "vector": VectorRetriever(store, get_embedder),
            "bm25": keyword_index,
        }
        return cls(chunks, retrievers, settings.retrieval)

    def retrieve(self, query: str, mode: RetrievalMode, k: int) -> RetrievalResult:
        if mode == "hybrid":
            hits = self._hybrid_hits(query, k)
        else:
            hits = [
                Hit(rank=rank, score=score, chunk=self._chunks_by_id[chunk_id])
                for rank, (chunk_id, score) in enumerate(
                    self._retrievers[mode].search(query, k), start=1
                )
            ]
        return RetrievalResult(query=query, mode=mode, k=k, hits=hits)

    def _hybrid_hits(self, query: str, k: int) -> list[Hit]:
        """Fuse each retriever's top candidates, then keep the best k (R4.3)."""
        candidates = max(self._settings.hybrid_candidates, k)
        rankings = {
            mode: retriever.search(query, candidates)
            for mode, retriever in self._retrievers.items()
        }
        fused = reciprocal_rank_fusion(rankings, self._settings.rrf_k)
        return [
            Hit(
                rank=rank,
                score=result.score,
                chunk=self._chunks_by_id[result.chunk_id],
                component_ranks=result.ranks,
            )
            for rank, result in enumerate(fused[:k], start=1)
        ]


def _load_chunks_or_fail(index_dir: Path) -> list[Chunk]:
    if not (index_dir / CHUNKS_FILENAME).is_file():
        raise RetrievalError(f"No index in {index_dir}. Run `rag ingest <dir>` first.")
    return load_chunks(index_dir)
