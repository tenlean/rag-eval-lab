"""Build the vector index for a set of chunks (R3.1).

A vector depends only on the embedding model and the exact text embedded. So
each row is stored with a hash of that text, and on the next ingest any chunk
whose text hash is already in the index (built with the same model) reuses its
vector. Only new or changed text is embedded, and the model isn't even loaded
when nothing needs embedding.
"""

import hashlib
import logging
from collections.abc import Callable

import numpy as np

from rag_eval_lab.config import IndexingSettings
from rag_eval_lab.embedding import Embedder, Vector
from rag_eval_lab.models import Chunk
from rag_eval_lab.vector_store import NumpyVectorStore

HEADING_SEPARATOR = " > "

logger = logging.getLogger(__name__)


def indexed_text(chunk: Chunk, settings: IndexingSettings) -> str:
    """The text that represents a chunk in the vector and keyword indexes.

    With `include_heading_path`, a chunk under "Guide > Installing" is indexed as
    "Guide > Installing" followed by its text, so short chunks still carry their topic.
    """
    if settings.include_heading_path and chunk.heading_path:
        return HEADING_SEPARATOR.join(chunk.heading_path) + "\n\n" + chunk.text
    return chunk.text


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_vector_index(
    chunks: list[Chunk],
    settings: IndexingSettings,
    model_name: str,
    get_embedder: Callable[[], Embedder],
    previous: NumpyVectorStore | None,
) -> tuple[NumpyVectorStore, int]:
    """Vectors for `chunks`, in order, reusing `previous` where the text is unchanged.

    `get_embedder` is only called if something needs embedding, because loading
    a model is slow. Returns the new store and how many chunks were embedded.
    """
    texts = [indexed_text(chunk, settings) for chunk in chunks]
    hashes = [text_hash(text) for text in texts]
    reusable: dict[str, Vector] = {}
    if previous is not None and previous.model == model_name:
        reusable = previous.vectors_by_text_hash()

    to_embed = [index for index, digest in enumerate(hashes) if digest not in reusable]
    dimension = previous.dimension if reusable and previous is not None else None
    new_vectors: dict[int, Vector] = {}
    if to_embed or dimension is None:
        embedder = get_embedder()
        dimension = embedder.dimension
        embedded = embedder.embed_documents([texts[index] for index in to_embed])
        new_vectors = dict(zip(to_embed, embedded, strict=True))
    logger.debug("embedded=%d reused=%d", len(to_embed), len(chunks) - len(to_embed))

    matrix = np.zeros((len(chunks), dimension), dtype=np.float32)
    for row, digest in enumerate(hashes):
        matrix[row] = new_vectors[row] if row in new_vectors else reusable[digest]
    store = NumpyVectorStore(model_name, [chunk.id for chunk in chunks], hashes, matrix)
    return store, len(to_embed)
