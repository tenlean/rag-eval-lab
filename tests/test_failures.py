"""Tests for failure classification (R9.1): one primary type per failed question."""

import pytest

from rag_eval_lab.answering import Answer, AnswerStatus, Citation, RetrievalInfo, SourceChunk
from rag_eval_lab.failures import FAILURE_TYPES, classify
from rag_eval_lab.judging import NOTHING_CITED, ClaimVerdict, Judgement

GIVEN = ["a.md#1", "b.md#2", "c.md#3"]
"""The chunks the model was given: the top k = 3 after retrieval."""


def answer(status: AnswerStatus = "answered", cites: tuple[str, ...] = ("a.md#1",)) -> Answer:
    return Answer(
        question="q",
        status=status,
        text="text",
        citations=[Citation(chunk_id=c, valid=c in GIVEN) for c in cites],
        chunks=[SourceChunk(rank=i, chunk_id=c, sha256="x") for i, c in enumerate(GIVEN, 1)],
        retrieval=RetrievalInfo(mode="hybrid", k=3, reranker=None),
        prompt_sha256="p",
        call=None,
    )


def judged(*supported: bool) -> Judgement:
    claims = [
        ClaimVerdict(claim=f"claim {i}", reason=f"reason {i}", supported=value)
        for i, value in enumerate(supported, start=1)
    ]
    return Judgement(
        claims=claims,
        faithfulness=sum(supported) / len(supported) if supported else None,
        prompt_sha256="j",
        call=None,
    )


ALL_SUPPORTED = judged(True, True)


def test_passing_answerable_question_has_no_failure() -> None:
    result = classify({"a.md#1"}, {"a.md#1": 1}, 30, answer(), ALL_SUPPORTED)

    assert (result.failure, result.problems) == (None, [])
    assert "every claim supported" in result.reason


def test_correct_abstention_on_an_unanswerable_question_passes() -> None:
    result = classify(set(), {}, 30, answer("not_found", ()), None)

    assert result.failure is None
    assert result.reason == "Correctly said the documents don't answer this."


def test_retrieval_miss_when_no_labelled_chunk_is_among_the_candidates() -> None:
    """R9.1 retrieval_miss: nothing to rerank, so the first stage is to blame."""
    result = classify({"z.md#9", "y.md#8"}, {}, 30, answer("not_found", ()), None)

    assert result.failure == "retrieval_miss"
    assert result.reason.startswith("None of the labelled chunks (y.md#8, z.md#9) was among")
    assert "top 30 candidates" in result.reason


def test_ranking_miss_when_a_labelled_chunk_was_a_candidate_below_the_cut_off() -> None:
    """R9.1 ranking_miss: the reason names the best-ranked labelled chunk and the cut-off."""
    result = classify({"z.md#9", "y.md#8"}, {"z.md#9": 14, "y.md#8": 7}, 30, answer(), None)

    assert result.failure == "ranking_miss"
    assert result.reason == "y.md#8 was #7 of 30 candidates, but only the top 3 reach the model."


def test_false_abstain_when_the_model_had_the_answer_but_said_not_found() -> None:
    """R9.1 false_abstain."""
    result = classify({"b.md#2", "z.md#9"}, {"b.md#2": 2}, 30, answer("not_found", ()), None)

    assert result.failure == "false_abstain"
    assert "it was given b.md#2" in result.reason


def test_false_answer_when_an_unanswerable_question_is_answered() -> None:
    """R9.1 false_answer: whatever the answer cites, the question had no answer to give."""
    result = classify(set(), {}, 30, answer(), ALL_SUPPORTED)

    assert result.failure == "false_answer"


def test_invalid_citation_when_the_answer_cites_a_chunk_it_was_never_given() -> None:
    """R9.1 invalid_citation."""
    result = classify({"a.md#1"}, {"a.md#1": 1}, 30, answer(cites=("a.md#1", "x.md#7")), None)

    assert result.failure == "invalid_citation"
    assert result.reason == "The answer cites x.md#7, which it was never given."


def test_unsupported_claim_quotes_the_first_unsupported_claim() -> None:
    """R9.1 unsupported_claim, from the judge's verdicts (R8.2)."""
    result = classify({"a.md#1"}, {"a.md#1": 1}, 30, answer(), judged(True, False, False))

    assert result.failure == "unsupported_claim"
    assert result.reason == (
        '2 of 3 claims aren\'t supported by the cited chunks, e.g. "claim 2": reason 2'
    )


def test_answer_citing_nothing_is_an_unsupported_claim() -> None:
    nothing = Judgement(
        claims=[], faithfulness=0.0, note=NOTHING_CITED, prompt_sha256="j", call=None
    )

    result = classify({"a.md#1"}, {"a.md#1": 1}, 30, answer(cites=()), nothing)

    assert result.failure == "unsupported_claim"
    assert result.reason == NOTHING_CITED


def test_unjudged_answer_cannot_fail_on_claims() -> None:
    result = classify({"a.md#1"}, {"a.md#1": 1}, 30, answer(), None)

    assert result.failure is None
    assert "weren't judged" in result.reason


@pytest.mark.parametrize(
    ("relevant", "ranks", "cites", "judgement", "expected"),
    [
        # Labelled chunk ranked out, and the answer also cites a made-up chunk and
        # makes an unsupported claim: ranking is the earliest stage that failed.
        ({"z.md#9"}, {"z.md#9": 12}, ("a.md#1", "x.md#7"), judged(False),
         ["ranking_miss", "invalid_citation", "unsupported_claim"]),
        # Unanswerable, answered with an invalid citation.
        (set(), {}, ("x.md#7",), judged(True), ["false_answer", "invalid_citation"]),
        # Invalid citation and an unsupported claim.
        ({"a.md#1"}, {"a.md#1": 1}, ("a.md#1", "x.md#7"), judged(True, False),
         ["invalid_citation", "unsupported_claim"]),
    ],
)  # fmt: skip
def test_primary_type_is_the_earliest_stage_and_all_problems_are_kept(
    relevant: set[str],
    ranks: dict[str, int],
    cites: tuple[str, ...],
    judgement: Judgement,
    expected: list[str],
) -> None:
    """R9.1: exactly one primary type, the earliest in pipeline order; the rest are listed."""
    result = classify(relevant, ranks, 30, answer(cites=cites), judgement)

    assert result.problems == expected
    assert result.failure == expected[0]


def test_failure_types_are_the_six_from_the_spec_in_pipeline_order() -> None:
    assert FAILURE_TYPES == (
        "retrieval_miss", "ranking_miss", "false_abstain", "false_answer",
        "invalid_citation", "unsupported_claim",
    )  # fmt: skip
