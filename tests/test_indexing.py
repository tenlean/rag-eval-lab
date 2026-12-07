"""Tests for building the vector index from chunks (R3.1)."""

import numpy as np
import pytest
from fakes import FakeEmbedder

from rag_eval_lab.config import IndexingSettings
from rag_eval_lab.embedding import Embedder
from rag_eval_lab.indexing import build_vector_index, indexed_text, text_hash
from rag_eval_lab.models import Chunk

WITH_HEADINGS = IndexingSettings(include_heading_path=True)
WITHOUT_HEADINGS = IndexingSettings(include_heading_path=False)


def make_chunk(chunk_id: str, text: str, heading_path: tuple[str, ...] = ()) -> Chunk:
    source, index = chunk_id.split("#")
    return Chunk(
        id=chunk_id,
        source=source,
        index=int(index),
        heading_path=heading_path,
        start=0,
        end=len(text),
        text=text,
    )


def test_indexed_text_puts_heading_path_first() -> None:
    chunk = make_chunk("g.md#0", "Run pip install.", ("Guide", "Installing"))

    assert indexed_text(chunk, WITH_HEADINGS) == "Guide > Installing\n\nRun pip install."
    assert indexed_text(chunk, WITHOUT_HEADINGS) == "Run pip install."


def test_indexed_text_without_headings_is_just_the_text() -> None:
    assert indexed_text(make_chunk("n.txt#0", "Plain."), WITH_HEADINGS) == "Plain."


def test_vectors_follow_chunk_order() -> None:
    """R3.1: row i of the matrix belongs to chunk i."""
    chunks = [make_chunk("a#0", "apples"), make_chunk("a#1", "pears")]
    embedder = FakeEmbedder()

    store, embedded = build_vector_index(
        chunks, WITH_HEADINGS, "fake-model", lambda: embedder, None
    )

    assert embedded == 2
    assert store.chunk_ids == ["a#0", "a#1"]
    assert store.search(embedder.embed_query("pears"), k=1)[0].chunk_id == "a#1"


def test_unchanged_text_reuses_vectors_even_if_the_chunk_id_moved() -> None:
    """Vectors are keyed by text, so a chunk that shifted position isn't re-embedded."""
    first, _ = build_vector_index(
        [make_chunk("a#0", "apples")], WITH_HEADINGS, "fake-model", FakeEmbedder, None
    )
    embedder = FakeEmbedder()

    second, embedded = build_vector_index(
        [make_chunk("a#0", "new intro"), make_chunk("a#1", "apples")],
        WITH_HEADINGS,
        "fake-model",
        lambda: embedder,
        first,
    )

    assert embedded == 1
    assert embedder.embedded_documents == ["new intro"]
    apples = text_hash("apples")
    assert np.array_equal(
        second.vectors_by_text_hash()[apples], first.vectors_by_text_hash()[apples]
    )


def test_model_is_not_loaded_when_everything_is_reused() -> None:
    chunks = [make_chunk("a#0", "apples")]
    first, _ = build_vector_index(chunks, WITH_HEADINGS, "fake-model", FakeEmbedder, None)

    def must_not_load() -> Embedder:
        pytest.fail("the model was loaded although nothing needed embedding")

    second, embedded = build_vector_index(chunks, WITH_HEADINGS, "fake-model", must_not_load, first)

    assert embedded == 0
    assert second.dimension == first.dimension


def test_empty_corpus_gives_an_empty_index() -> None:
    store, embedded = build_vector_index([], WITH_HEADINGS, "fake-model", FakeEmbedder, None)

    assert embedded == 0
    assert store.chunk_ids == []
    assert store.dimension == 64
