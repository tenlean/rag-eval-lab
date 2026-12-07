"""Store chunk vectors and find the closest ones to a query (R3.1, R3.2, R4.1).

The store is a NumPy matrix with one unit-length row per chunk, searched
exactly: the query is compared with every row. For a corpus of a few thousand
chunks that takes milliseconds, and exact search means retrieval metrics are
never blurred by an approximate index. See docs/decisions/003-vector-store.md.

On disk it is two files in the index directory:

- `vectors.npy`: the float32 matrix.
- `vectors.json`: the embedding model, the dimension, and for each row its chunk
  ID and a hash of the exact text that was embedded.
"""

import io
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from rag_eval_lab.embedding import Vector, Vectors
from rag_eval_lab.files import write_atomically

VECTORS_FILENAME = "vectors.npy"
VECTOR_INFO_FILENAME = "vectors.json"


class VectorIndexError(Exception):
    """Raised when the vector index is missing, damaged or built with another model."""


class ScoredChunkId(NamedTuple):
    chunk_id: str
    score: float


class VectorStore(Protocol):
    """Anything that can return the chunks closest to a query vector."""

    @property
    def model(self) -> str: ...

    def search(self, query: Vector, k: int) -> list[ScoredChunkId]: ...


class VectorIndexInfo(BaseModel):
    """What the vectors were built with, saved next to them (R3.2)."""

    model_config = ConfigDict(frozen=True)

    model: str
    dimension: int
    chunk_ids: list[str]
    text_hashes: list[str]
    """SHA-256 of the exact text embedded for each row, so ingest can reuse vectors."""


class NumpyVectorStore:
    """Exact cosine-similarity search over an in-memory matrix of unit vectors."""

    def __init__(
        self, model: str, chunk_ids: list[str], text_hashes: list[str], vectors: Vectors
    ) -> None:
        if len(text_hashes) != len(chunk_ids):
            raise VectorIndexError(f"Expected {len(chunk_ids)} text hashes, got {len(text_hashes)}")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunk_ids):
            raise VectorIndexError(
                f"Expected {len(chunk_ids)} vectors, got an array of shape {vectors.shape}"
            )
        self._info = VectorIndexInfo(
            model=model,
            dimension=int(vectors.shape[1]),
            chunk_ids=chunk_ids,
            text_hashes=text_hashes,
        )
        self._vectors = vectors

    @property
    def model(self) -> str:
        return self._info.model

    @property
    def dimension(self) -> int:
        return self._info.dimension

    @property
    def chunk_ids(self) -> list[str]:
        return list(self._info.chunk_ids)

    def vectors_by_text_hash(self) -> dict[str, Vector]:
        """Stored vectors keyed by the hash of the text they were made from.

        A vector depends only on the model and the exact text, so any chunk whose
        text hash appears here can reuse the vector instead of being embedded again.
        """
        return {
            text_hash: self._vectors[row] for row, text_hash in enumerate(self._info.text_hashes)
        }

    def require_model(self, model: str) -> None:
        """Refuse to use vectors made by a different model (R3.2)."""
        if model != self.model:
            raise VectorIndexError(
                f"The index was built with embedding model {self.model!r}, but rag.toml "
                f"says {model!r}. Run `rag ingest` again to rebuild it."
            )

    def search(self, query: Vector, k: int) -> list[ScoredChunkId]:
        """The k chunks most similar to the query, best first (R4.1).

        Rows and query are unit length, so the dot product is the cosine
        similarity. Ties are broken by chunk ID, so results are deterministic.
        """
        if query.shape != (self.dimension,):
            raise VectorIndexError(
                f"Query vector has shape {query.shape}, but the index holds "
                f"{self.dimension}-dimensional vectors"
            )
        scores = self._vectors @ query
        ranked = sorted(
            range(len(scores)), key=lambda row: (-scores[row], self._info.chunk_ids[row])
        )
        return [ScoredChunkId(self._info.chunk_ids[row], float(scores[row])) for row in ranked[:k]]

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        np.save(buffer, self._vectors, allow_pickle=False)
        write_atomically(index_dir / VECTORS_FILENAME, buffer.getvalue())
        write_atomically(index_dir / VECTOR_INFO_FILENAME, self._info.model_dump_json() + "\n")

    @classmethod
    def load(cls, index_dir: Path) -> "NumpyVectorStore":
        """Load a saved store, checking the two files agree with each other."""
        info_path = index_dir / VECTOR_INFO_FILENAME
        vectors_path = index_dir / VECTORS_FILENAME
        if not info_path.is_file() or not vectors_path.is_file():
            raise VectorIndexError(f"No vector index in {index_dir}. Run `rag ingest <dir>` first.")
        try:
            info = VectorIndexInfo.model_validate_json(info_path.read_text(encoding="utf-8"))
            # allow_pickle=False: a .npy file must never be able to run code when loaded.
            vectors = np.load(vectors_path, allow_pickle=False)
        except (ValidationError, ValueError, OSError) as error:
            raise VectorIndexError(
                f"The vector index in {index_dir} is damaged ({error}). Run `rag ingest` again."
            ) from error
        try:
            store = cls(
                info.model,
                info.chunk_ids,
                info.text_hashes,
                vectors.astype(np.float32, copy=False),
            )
        except VectorIndexError as error:
            raise VectorIndexError(
                f"The vector index in {index_dir} is damaged ({error}). Run `rag ingest` again."
            ) from error
        if store.dimension != info.dimension:
            raise VectorIndexError(
                f"The vector index in {index_dir} is damaged: vectors have "
                f"{store.dimension} dimensions but vectors.json says {info.dimension}. "
                "Run `rag ingest` again."
            )
        return store
