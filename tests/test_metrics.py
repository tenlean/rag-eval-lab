"""Tests for retrieval metrics against hand-computed values (R8.1, N3)."""

import math

import pytest

from rag_eval_lab.metrics import (
    first_relevant_rank,
    mean,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

# Five results; 3 of the 4 relevant chunks were found, at ranks 1, 3 and 5.
RETRIEVED = ["a", "x", "b", "y", "c"]
RELEVANT = {"a", "b", "c", "d"}


def test_recall_at_k_counts_the_fraction_of_relevant_chunks_found() -> None:
    """R8.1: recall@k for k = 1, 3, 5 and 10."""
    assert recall_at_k(RETRIEVED, RELEVANT, 1) == pytest.approx(1 / 4)
    assert recall_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(2 / 4)
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(3 / 4)
    assert recall_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(3 / 4)  # only 5 retrieved


def test_recall_with_a_single_relevant_chunk_is_zero_or_one() -> None:
    assert recall_at_k(["x", "a"], {"a"}, 1) == 0.0
    assert recall_at_k(["x", "a"], {"a"}, 2) == 1.0


def test_reciprocal_rank_uses_the_first_relevant_chunk() -> None:
    """R8.1: MRR is built from 1 / rank of the first hit."""
    assert reciprocal_rank(RETRIEVED, RELEVANT) == 1.0
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_first_relevant_rank() -> None:
    assert first_relevant_rank(["x", "y", "a", "b"], {"a", "b"}) == 3
    assert first_relevant_rank(["x"], {"a"}) is None


def test_ndcg_matches_hand_computation() -> None:
    """R8.1: hits at ranks 1, 3 and 5 out of 4 relevant chunks.

    DCG  = 1/log2(2) + 1/log2(4) + 1/log2(6)           = 1.886853
    IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) + 1/log2(5) = 2.561606
    nDCG = 1.886853 / 2.561606 = 0.736590
    """
    assert ndcg_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(0.736590, abs=1e-6)


def test_ndcg_is_one_for_a_perfect_ranking_and_zero_for_no_hits() -> None:
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_ndcg_single_relevant_chunk_at_rank_three() -> None:
    assert ndcg_at_k(["x", "y", "a"], {"a"}, 10) == pytest.approx(1 / math.log2(4))


def test_ndcg_ideal_is_capped_at_k() -> None:
    """With more relevant chunks than k, a top-k full of hits is still perfect."""
    assert ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2) == pytest.approx(1.0)


def test_metrics_need_at_least_one_relevant_chunk() -> None:
    """Unanswerable questions have no relevant chunks and are scored separately."""
    with pytest.raises(ValueError, match="at least one relevant chunk"):
        recall_at_k(["a"], set(), 1)


def test_mean() -> None:
    assert mean([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean([]) == 0.0
