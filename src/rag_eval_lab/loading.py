"""Load neural models lazily, on the configured device, and remember what was used.

Commands create one ModelLoader and hand its methods to the stages that may
need a model. A model is only loaded the first time it is asked for, so
commands that never embed (BM25 search, an unchanged re-ingest) don't pay for
PyTorch at all. `devices()` reports where each loaded model ran, for run
records and terminal output.
"""

from rag_eval_lab.config import Settings
from rag_eval_lab.devices import describe_device, resolve_device
from rag_eval_lab.embedding import Embedder, create_embedder


class ModelLoader:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device: str | None = None
        self._embedder: Embedder | None = None

    def device(self) -> str:
        if self._device is None:
            self._device = resolve_device(self._settings.compute.device)
        return self._device

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = create_embedder(self._settings.embedding, self.device())
        return self._embedder

    def devices(self) -> dict[str, str]:
        """Where each model that has actually been loaded runs, e.g. {"embedding": "cpu"}."""
        loaded: dict[str, str] = {}
        if self._embedder is not None:
            loaded["embedding"] = describe_device(self._embedder.device)
        return loaded
