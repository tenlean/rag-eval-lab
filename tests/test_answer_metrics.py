"""Answer metrics against hand-computed values (R8.2, N3)."""

import pytest

from rag_eval_lab.answer_metrics import (
    abstention_precision,
    abstention_recall,
    citation_validity,
    mean_faithfulness,
)
from rag_eval_lab.answering import Answer, Citation, RetrievalInfo
from rag_eval_lab.judging import Judgement


def answer_citing(*valid: bool) -> Answer:
    return Answer(
        question="q",
        status="answered",
        text="t",
        citations=[Citation(chunk_id=f"c{i}", valid=v) for i, v in enumerate(valid)],
        chunks=[],
        retrieval=RetrievalInfo(mode="bm25", k=5, reranker=None),
        prompt_sha256="p",
        call=None,
    )


def judgement(faithfulness: float | None) -> Judgement:
    return Judgement(claims=[], faithfulness=faithfulness, prompt_sha256="j", call=None)


def test_citation_validity_counts_every_citation() -> None:
    """R8.2: 3 valid + (0 valid of 1) → 3/4, not the mean of per-answer rates (0.5)."""
    answers = [answer_citing(True, True, True), answer_citing(False), answer_citing()]

    assert citation_validity(answers) == 0.75


def test_citation_validity_is_undefined_without_citations() -> None:
    assert citation_validity([answer_citing()]) is None


def test_faithfulness_averages_answers_and_skips_undefined_ones() -> None:
    """R8.2: (1.0 + 0.5 + 0.0) / 3; an answer with no claims found isn't counted."""
    scores = [judgement(1.0), judgement(0.5), judgement(0.0), judgement(None)]

    assert mean_faithfulness(scores) == pytest.approx(0.5)
    assert mean_faithfulness([judgement(None)]) is None


# Six questions: answerable? / abstained?
ANSWERABLE = [True, True, True, True, False, False]
ABSTAINED = [False, False, True, False, True, False]


def test_abstention_precision() -> None:
    """R8.2: 2 abstentions, 1 on an unanswerable question → 1/2."""
    assert abstention_precision(ANSWERABLE, ABSTAINED) == 0.5


def test_abstention_recall() -> None:
    """R8.2: 2 unanswerable questions, 1 abstained on → 1/2."""
    assert abstention_recall(ANSWERABLE, ABSTAINED) == 0.5


def test_perfect_abstention() -> None:
    abstained = [not can_answer for can_answer in ANSWERABLE]

    assert abstention_precision(ANSWERABLE, abstained) == 1.0
    assert abstention_recall(ANSWERABLE, abstained) == 1.0


def test_abstention_scores_are_undefined_when_there_is_nothing_to_divide_by() -> None:
    """Never abstaining has no precision; a set with no unanswerable question has no recall."""
    assert abstention_precision([True, False], [False, False]) is None
    assert abstention_recall([True, True], [True, False]) is None
