"""Turn text into vectors (R3.1).

Everything outside this module talks to the `Embedder` protocol, so a hosted
embedding model can be swapped in later without touching indexing or retrieval.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from rag_eval_lab.config import EmbeddingSettings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

Vectors = npt.NDArray[np.float32]
"""A 2-D array with one unit-length row per text."""
Vector = npt.NDArray[np.float32]
"""A 1-D unit-length array."""


class EmbeddingError(Exception):
    """Raised when the embedding model can't be loaded or used."""


class Embedder(Protocol):
    """Anything that can embed documents and queries into unit-length vectors.

    Documents and queries have separate methods because some models expect an
    instruction in front of queries only.
    """

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def device(self) -> str:
        """Where the model runs, e.g. "cpu" or "cuda"."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors: ...

    def embed_query(self, text: str) -> Vector: ...


class SentenceTransformerEmbedder:
    """A local sentence-transformers model, run on the CPU by default."""

    def __init__(self, settings: EmbeddingSettings, device: str = "cpu") -> None:
        self._settings = settings
        self._device = device
        self._model = _load_model(settings.model, device)
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise EmbeddingError(f"Model {settings.model!r} doesn't report its dimension")
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return self._settings.model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return self._device

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return self._encode(texts, prompt=None)

    def embed_query(self, text: str) -> Vector:
        vectors = self._encode([text], prompt=self._settings.query_instruction or None)
        query_vector: Vector = vectors[0]
        return query_vector

    def _encode(self, texts: Sequence[str], prompt: str | None) -> Vectors:
        vectors = self._model.encode(
            list(texts),
            prompt=prompt,
            batch_size=self._settings.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def _load_model(model: str, device: str) -> "SentenceTransformer":
    """Load a model from the local cache, downloading it only if it isn't there.

    Trying the cache first means queries never wait on, or need, the network
    once the model has been downloaded.
    """
    # Imported here because loading PyTorch takes seconds; commands that never
    # embed (such as `rag --help` or BM25-only search) stay fast.
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as transformers_logging

    # Hide the "Loading weights" bar; transformers ships this function without type hints.
    transformers_logging.disable_progress_bar()  # type: ignore[no-untyped-call]
    try:
        return SentenceTransformer(model, device=device, local_files_only=True)
    except OSError:
        pass  # not cached yet
    try:
        return SentenceTransformer(model, device=device)
    except OSError as error:
        raise EmbeddingError(
            f"Could not load embedding model {model!r}. The first run downloads it "
            f"from Hugging Face, so check your internet connection and the model "
            f"name in rag.toml. ({error})"
        ) from error


def create_embedder(settings: EmbeddingSettings, device: str = "cpu") -> Embedder:
    """Build the embedder named in the settings, on the given device."""
    if settings.backend == "sentence-transformers":
        return SentenceTransformerEmbedder(settings, device)
    raise EmbeddingError(f"Unknown embedding backend {settings.backend!r}")
