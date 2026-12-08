"""Re-score retrieved candidates with a cross-encoder (R5).

A cross-encoder reads the question and a chunk *together* and outputs one
relevance score. That is more accurate than comparing separately computed
embeddings, but far slower, so it only re-orders a short list of candidates
from the first-stage retriever. See docs/decisions/009-reranker.md.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

from rag_eval_lab.config import IndexingSettings, RerankSettings, RetrievalMode, Settings
from rag_eval_lab.devices import GPU_MEMORY_HINT, GpuOutOfMemoryError
from rag_eval_lab.hub import ModelLoadError, load_cache_first
from rag_eval_lab.indexing import indexed_text
from rag_eval_lab.retrieval import Hit, RetrievalResult, Searcher

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class RerankError(Exception):
    """Raised when the reranker can't be loaded or isn't configured."""


class Reranker(Protocol):
    """Anything that scores how well each text answers a query. Higher is better."""

    @property
    def model_name(self) -> str: ...

    @property
    def device(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder."""

    def __init__(self, model: str, batch_size: int, device: str = "cpu") -> None:
        self._name = model
        self._batch_size = batch_size
        self._device = device
        self._model = _load_model(model, device)

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def device(self) -> str:
        return self._device

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        import torch

        try:
            scores = self._model.predict(
                [(query, text) for text in texts],
                batch_size=self._batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except torch.OutOfMemoryError as error:
            raise GpuOutOfMemoryError(
                f"Ran out of GPU memory while reranking with {self._name!r}. Try a smaller "
                f"rerank.batch_size. {GPU_MEMORY_HINT}"
            ) from error
        return [float(score) for score in scores]


def _load_model(model: str, device: str) -> "CrossEncoder":
    # Imported here because loading PyTorch takes seconds.
    from sentence_transformers import CrossEncoder

    try:
        # mypy can't infer CrossEncoder's type through the generic helper.
        cross_encoder: CrossEncoder = load_cache_first(CrossEncoder, model, device, "reranker")
    except ModelLoadError as error:
        raise RerankError(str(error)) from error
    return cross_encoder


def create_reranker(settings: RerankSettings, device: str = "cpu") -> Reranker:
    """Build the reranker named in the settings."""
    if not settings.model:
        raise RerankError("No reranker is configured: set rerank.model in rag.toml.")
    return CrossEncoderReranker(settings.model, settings.batch_size, device)


def rerank(
    candidates: RetrievalResult, reranker: Reranker, k: int, indexing: IndexingSettings
) -> RetrievalResult:
    """Re-score the first-stage candidates and keep the best k (R5.1).

    The reranker sees the same indexed text as the retrievers (heading path, then
    chunk text). Equal scores keep their first-stage order, so results are
    deterministic. Each hit keeps its first-stage rank and score.
    """
    hits = candidates.hits
    scores = reranker.score(candidates.query, [indexed_text(hit.chunk, indexing) for hit in hits])
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], hits[i].rank))
    reranked = [
        Hit(
            rank=new_rank,
            score=scores[i],
            chunk=hits[i].chunk,
            component_ranks=hits[i].component_ranks,
            retrieval_rank=hits[i].rank,
            retrieval_score=hits[i].score,
        )
        for new_rank, i in enumerate(order[:k], start=1)
    ]
    return RetrievalResult(
        query=candidates.query,
        mode=candidates.mode,
        k=k,
        hits=reranked,
        reranker=reranker.model_name,
    )


def retrieve(
    searcher: Searcher,
    query: str,
    mode: RetrievalMode,
    k: int,
    settings: Settings,
    get_reranker: Callable[[], Reranker] | None,
) -> RetrievalResult:
    """First-stage retrieval, then reranking if a reranker is given (R5.2: it can be off).

    With a reranker, the first stage fetches `rerank.candidates` results and the
    reranker keeps the best k; without one, the first stage returns k directly.
    """
    if get_reranker is None:
        return searcher.retrieve(query, mode, k)
    candidates = searcher.retrieve(query, mode, settings.rerank.candidates)
    return rerank(candidates, get_reranker(), k, settings.indexing)
