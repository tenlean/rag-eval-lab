"""Re-score retrieved candidates with a cross-encoder (R5).

A cross-encoder reads the question and a chunk *together* and outputs one
relevance score. That is more accurate than comparing separately computed
embeddings, but far slower, so it only re-orders a short list of candidates
from the first-stage retriever. See docs/decisions/009-reranker.md.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from rag_eval_lab.config import RerankSettings
from rag_eval_lab.hub import ModelLoadError, load_cache_first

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
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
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
