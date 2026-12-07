"""Tests for BM25 keyword search against hand-computed scores (R4.2)."""

import math

import pytest

from rag_eval_lab.bm25 import BM25Index, tokenize

K1 = 1.2
B = 0.75

# Three documents of lengths 3, 6 and 3 words: the average length is 4.
CORPUS = [
    ("d0", "The cat sat"),
    ("d1", "the dog sat on the mat"),
    ("d2", "cats and dogs"),
]


@pytest.fixture
def index() -> BM25Index:
    return BM25Index(CORPUS, k1=K1, b=B)


def test_tokenizer_lowercases_and_keeps_words_and_numbers() -> None:
    assert tokenize("Set WIDGET_HOME, then run v2.0!") == [
        "set",
        "widget_home",
        "then",
        "run",
        "v2",
        "0",
    ]


def test_idf_matches_hand_computed_values(index: BM25Index) -> None:
    """IDF = ln(1 + (N - n + 0.5) / (n + 0.5)) with N = 3 documents."""
    assert index.idf("cat") == pytest.approx(math.log(1 + 2.5 / 1.5))  # in 1 document
    assert index.idf("sat") == pytest.approx(math.log(1 + 1.5 / 2.5))  # in 2 documents
    assert index.idf("zebra") == pytest.approx(math.log(1 + 3.5 / 0.5))  # in none


def test_idf_stays_positive_for_very_common_words() -> None:
    """Lucene's IDF never goes negative, unlike Robertson's original formula."""
    index = BM25Index([("a", "the x"), ("b", "the y"), ("c", "the z")], k1=K1, b=B)

    assert index.idf("the") > 0


def test_single_term_score_matches_hand_computation(index: BM25Index) -> None:
    """R4.2: d0 has 'cat' once and 3 words, against an average length of 4.

    score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * 3/4))
          = ln(8/3) * 2.2 / (1 + 1.2 * 0.8125) = 0.98083 * 1.11392 = 1.09257
    """
    results = index.search("cat", k=5)

    assert [r.chunk_id for r in results] == ["d0"]
    assert results[0].score == pytest.approx(1.09257, abs=1e-5)


def test_multi_term_score_adds_each_term(index: BM25Index) -> None:
    """R4.2: 'the sat' sums both words' contributions; d1 has 'the' twice in 6 words."""
    idf_the = math.log(1 + 1.5 / 2.5)
    idf_sat = math.log(1 + 1.5 / 2.5)

    def term_score(idf: float, tf: int, length: int) -> float:
        return idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / 4))

    expected_d0 = term_score(idf_the, 1, 3) + term_score(idf_sat, 1, 3)
    expected_d1 = term_score(idf_the, 2, 6) + term_score(idf_sat, 1, 6)

    scores = dict(index.search("the sat", k=5))

    assert scores == {"d0": pytest.approx(expected_d0), "d1": pytest.approx(expected_d1)}


def test_results_are_ranked_and_cut_to_k(index: BM25Index) -> None:
    results = index.search("the sat", k=1)

    assert len(results) == 1
    assert results[0].chunk_id == "d0"  # shorter document, same words: scores higher


def test_chunks_without_any_query_word_are_left_out(index: BM25Index) -> None:
    """A zero score means "no keyword match", so it isn't a result at all."""
    assert index.search("zebra", k=5) == []


def test_repeating_a_query_word_does_not_change_scores(index: BM25Index) -> None:
    assert index.search("cat cat cat", k=5) == index.search("cat", k=5)


def test_no_stemming_so_plurals_do_not_match(index: BM25Index) -> None:
    """A known limitation: 'cats' doesn't match 'cat'. Vector search covers this case."""
    assert [r.chunk_id for r in index.search("cats", k=5)] == ["d2"]


def test_ties_are_broken_by_chunk_id() -> None:
    index = BM25Index([("b", "same words"), ("a", "same words")], k1=K1, b=B)

    assert [r.chunk_id for r in index.search("same", k=2)] == ["a", "b"]


def test_empty_corpus_returns_nothing() -> None:
    assert BM25Index([], k1=K1, b=B).search("anything", k=3) == []
