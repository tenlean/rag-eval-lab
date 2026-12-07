"""Tests for the NumPy vector store (R3.1, R3.2, R4.1)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rag_eval_lab.vector_store import (
    VECTOR_INFO_FILENAME,
    VECTORS_FILENAME,
    NumpyVectorStore,
    VectorIndexError,
)


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def make_store(model: str, chunk_ids: list[str], vectors: np.ndarray) -> NumpyVectorStore:
    return NumpyVectorStore(model, chunk_ids, [f"hash-{id}" for id in chunk_ids], vectors)


@pytest.fixture
def store() -> NumpyVectorStore:
    """Three 2-D unit vectors at 0°, 45° and 90°."""
    vectors = np.stack([unit(1, 0), unit(1, 1), unit(0, 1)])
    return make_store("fake-model", ["a.md#0", "a.md#1", "b.md#0"], vectors)


def test_search_returns_top_k_by_cosine_similarity(store: NumpyVectorStore) -> None:
    """R4.1: hand-computed cosines for a query at 0° are 1, cos 45° and 0."""
    results = store.search(unit(1, 0), k=2)

    assert [r.chunk_id for r in results] == ["a.md#0", "a.md#1"]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(np.sqrt(0.5))


def test_k_larger_than_index_returns_everything(store: NumpyVectorStore) -> None:
    assert len(store.search(unit(0, 1), k=10)) == 3


def test_ties_are_broken_by_chunk_id() -> None:
    """Equal scores must come back in the same order every time."""
    vectors = np.stack([unit(1, 0), unit(1, 0), unit(1, 0)])
    store = make_store("m", ["c#0", "a#0", "b#0"], vectors)

    assert [r.chunk_id for r in store.search(unit(1, 0), k=3)] == ["a#0", "b#0", "c#0"]


def test_query_with_wrong_dimension_is_rejected(store: NumpyVectorStore) -> None:
    with pytest.raises(VectorIndexError, match="shape"):
        store.search(unit(1, 0, 0), k=1)


def test_save_and_load_round_trip(store: NumpyVectorStore, tmp_path: Path) -> None:
    """R3.1, R3.2: vectors are stored with the model name and dimension."""
    store.save(tmp_path)

    info = json.loads((tmp_path / VECTOR_INFO_FILENAME).read_text())
    assert info["model"] == "fake-model"
    assert info["dimension"] == 2
    loaded = NumpyVectorStore.load(tmp_path)
    assert loaded.chunk_ids == store.chunk_ids
    assert loaded.search(unit(0, 1), k=3) == store.search(unit(0, 1), k=3)


def test_index_built_with_another_model_is_refused(store: NumpyVectorStore) -> None:
    """R3.2: querying with a different embedding model is an error, not bad results."""
    store.require_model("fake-model")

    with pytest.raises(VectorIndexError, match="built with embedding model 'fake-model'"):
        store.require_model("other-model")


def test_missing_index_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(VectorIndexError, match="Run `rag ingest"):
        NumpyVectorStore.load(tmp_path)


def test_mismatched_files_are_reported_as_damaged(store: NumpyVectorStore, tmp_path: Path) -> None:
    store.save(tmp_path)
    np.save(tmp_path / VECTORS_FILENAME, np.zeros((2, 2), dtype=np.float32))

    with pytest.raises(VectorIndexError, match="damaged"):
        NumpyVectorStore.load(tmp_path)


def test_pickled_arrays_are_never_loaded(store: NumpyVectorStore, tmp_path: Path) -> None:
    """Loading the index must never run code hidden in the .npy file."""
    store.save(tmp_path)
    np.save(tmp_path / VECTORS_FILENAME, np.array([object()], dtype=object), allow_pickle=True)

    with pytest.raises(VectorIndexError, match="damaged"):
        NumpyVectorStore.load(tmp_path)


def test_empty_store_searches_to_nothing() -> None:
    store = make_store("m", [], np.zeros((0, 4), dtype=np.float32))

    assert store.search(unit(1, 0, 0, 0), k=5) == []


def test_vectors_can_be_looked_up_by_text_hash(store: NumpyVectorStore) -> None:
    """Ingest reuses a stored vector whenever the same text is embedded again."""
    by_hash = store.vectors_by_text_hash()

    assert set(by_hash) == {"hash-a.md#0", "hash-a.md#1", "hash-b.md#0"}
    assert np.allclose(by_hash["hash-b.md#0"], unit(0, 1))
