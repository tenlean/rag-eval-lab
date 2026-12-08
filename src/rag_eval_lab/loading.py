"""Load neural models (embedder, reranker) lazily on the configured device, and record it.

Commands create one ModelLoader and hand its methods to the stages that may
need a model. A model is only loaded the first time it is asked for, so
commands that never embed (BM25 search, an unchanged re-ingest) don't pay for
PyTorch at all. `devices()` reports where each loaded model ran, for run
records and terminal output.
"""

import logging
from collections.abc import Callable

from rag_eval_lab.config import Settings
from rag_eval_lab.devices import GpuOutOfMemoryError, describe_device, resolve_device
from rag_eval_lab.embedding import Embedder, create_embedder
from rag_eval_lab.reranking import Reranker, create_reranker

logger = logging.getLogger(__name__)


class ModelLoader:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device: str | None = None
        self._embedder: Embedder | None = None
        self._reranker: Reranker | None = None

    def device(self) -> str:
        if self._device is None:
            self._device = resolve_device(self._settings.compute.device)
        return self._device

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = self._load(
                lambda device: create_embedder(self._settings.embedding, device), "embedding"
            )
        return self._embedder

    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = self._load(
                lambda device: create_reranker(self._settings.rerank, device), "reranker"
            )
        return self._reranker

    def _load[ModelT](self, build: Callable[[str], ModelT], kind: str) -> ModelT:
        """Load on the chosen device. With device = "auto", a model that doesn't fit in
        the free GPU memory is loaded on the CPU instead, and the run reports that."""
        device = self.device()
        try:
            return build(device)
        except GpuOutOfMemoryError as error:
            if self._settings.compute.device != "auto" or device == "cpu":
                raise
            logger.warning("%s Using the CPU for the %s model instead.", error, kind)
            return build("cpu")

    def devices(self) -> dict[str, str]:
        """Where each model that has actually been loaded runs, e.g. {"embedding": "cpu"}."""
        loaded: dict[str, str] = {}
        if self._embedder is not None:
            loaded["embedding"] = describe_device(self._embedder.device)
        if self._reranker is not None:
            loaded["reranker"] = describe_device(self._reranker.device)
        return loaded
