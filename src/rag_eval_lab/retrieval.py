"""Find the chunks most relevant to a question (R4).

Each retriever returns chunk IDs with scores, best first. `SearchIndex` loads
the saved index, runs the retriever for the chosen mode, and attaches the full
chunk to each result so it can be shown or passed to a model.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.bm25 import BM25Index
from rag_eval_lab.config import RetrievalMode, Settings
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
    """Cosine similarity for vector search, BM25 score for keyword search.
    Only comparable within one mode."""
    chunk: Chunk


class RetrievalResult(BaseModel):
    """The chunks retrieved for one query, best first."""

    model_config = ConfigDict(frozen=True)

    query: str
    mode: RetrievalMode
    k: int
    hits: list[Hit]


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


class SearchIndex:
    """The saved chunks plus one retriever per mode."""

    def __init__(self, chunks: list[Chunk], retrievers: dict[RetrievalMode, Retriever]) -> None:
        self._chunks_by_id = {chunk.id: chunk for chunk in chunks}
        self._retrievers = retrievers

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
        return cls(chunks, {"vector": VectorRetriever(store, get_embedder), "bm25": keyword_index})

    def retrieve(self, query: str, mode: RetrievalMode, k: int) -> RetrievalResult:
        scored = self._retrievers[mode].search(query, k)
        hits = [
            Hit(rank=rank, score=score, chunk=self._chunks_by_id[chunk_id])
            for rank, (chunk_id, score) in enumerate(scored, start=1)
        ]
        return RetrievalResult(query=query, mode=mode, k=k, hits=hits)


def _load_chunks_or_fail(index_dir: Path) -> list[Chunk]:
    if not (index_dir / CHUNKS_FILENAME).is_file():
        raise RetrievalError(f"No index in {index_dir}. Run `rag ingest <dir>` first.")
    return load_chunks(index_dir)
