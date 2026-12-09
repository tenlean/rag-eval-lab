"""Give every failed question exactly one primary failure type (R9.1).

The primary type is the earliest stage of the pipeline that went wrong:
retrieval, then ranking, then the decision to answer or abstain, then the
citations, then the claims. A later stage can't be blamed for working from bad
input, so a question whose labelled chunks never reached the model is a
retrieval or ranking failure, whatever the model then did. Every problem found
is still listed, so nothing is hidden behind the primary type. See
docs/decisions/014-failure-classification.md.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.answering import Answer
from rag_eval_lab.judging import Judgement

FailureType = Literal[
    "retrieval_miss",
    "ranking_miss",
    "false_abstain",
    "false_answer",
    "invalid_citation",
    "unsupported_claim",
]

FAILURE_TYPES: tuple[FailureType, ...] = (
    "retrieval_miss",
    "ranking_miss",
    "false_abstain",
    "false_answer",
    "invalid_citation",
    "unsupported_claim",
)
"""Every failure type, earliest pipeline stage first: the order that decides the primary type."""

FAILURE_MEANINGS: dict[FailureType, str] = {
    "retrieval_miss": "No labelled chunk among the first-stage candidates",
    "ranking_miss": "A labelled chunk was a candidate, but not in the top k given to the model",
    "false_abstain": 'The model had a labelled chunk but said "not found"',
    "false_answer": "The question is unanswerable, but the model answered",
    "invalid_citation": "The answer cites a chunk it was never given",
    "unsupported_claim": "The judge found a claim the cited chunks don't support",
}
"""One line per failure type, for reports."""


class Classification(BaseModel):
    model_config = ConfigDict(frozen=True)

    failure: FailureType | None
    """The primary failure type, or None if the question passed."""
    problems: list[FailureType]
    """Every failure type that applies, in FAILURE_TYPES order; the first is `failure`."""
    reason: str
    """Why the question got its primary type (or passed), in one or two sentences."""


def classify(
    relevant: set[str],
    candidate_ranks: dict[str, int],
    candidates: int,
    answer: Answer,
    judgement: Judgement | None,
) -> Classification:
    """Find what went wrong with one question.

    `relevant` holds the labelled chunk ids (empty for an unanswerable question),
    `candidate_ranks` the first-stage rank of each labelled chunk found among the
    top `candidates` results, and `answer` the chunks the model was given and
    what it said. `judgement` is None if the answer wasn't judged.
    """
    found: dict[FailureType, str] = {}
    given = [chunk.chunk_id for chunk in answer.chunks]
    answered = answer.status == "answered"

    if relevant and not relevant & set(given):
        if not candidate_ranks:
            found["retrieval_miss"] = (
                f"None of the labelled chunks ({_list(sorted(relevant))}) was among the "
                f"top {candidates} candidates, so no reranking or cut-off could have helped."
            )
        else:
            best = min(candidate_ranks, key=lambda chunk_id: candidate_ranks[chunk_id])
            found["ranking_miss"] = (
                f"{best} was #{candidate_ranks[best]} of {candidates} candidates, "
                f"but only the top {answer.retrieval.k} reach the model."
            )
    if relevant and not answered and relevant & set(given):
        seen = [chunk_id for chunk_id in given if chunk_id in relevant]
        found["false_abstain"] = (
            f"The model said the documents don't answer this, but it was given "
            f"{_list(seen)}, which the labels say contain the answer."
        )
    if not relevant and answered:
        found["false_answer"] = (
            "The documents don't answer this question, but the model answered instead of saying so."
        )
    if answered and answer.invalid_citations:
        found["invalid_citation"] = (
            f"The answer cites {_list(answer.invalid_citations)}, which it was never given."
        )
    if answered and judgement is not None and _has_unsupported_claim(judgement):
        found["unsupported_claim"] = _unsupported_reason(judgement)

    problems = [failure for failure in FAILURE_TYPES if failure in found]
    if not problems:
        return Classification(failure=None, problems=[], reason=_pass_reason(answer, judgement))
    return Classification(failure=problems[0], problems=problems, reason=found[problems[0]])


def _has_unsupported_claim(judgement: Judgement) -> bool:
    return judgement.faithfulness is not None and judgement.faithfulness < 1.0


def _unsupported_reason(judgement: Judgement) -> str:
    if not judgement.claims:
        return judgement.note or "No claim is supported by the cited chunks."
    unsupported = judgement.unsupported
    first = unsupported[0]
    return (
        f"{len(unsupported)} of {len(judgement.claims)} claims aren't supported by the "
        f'cited chunks, e.g. "{first.claim}": {first.reason}'
    )


def _pass_reason(answer: Answer, judgement: Judgement | None) -> str:
    if answer.status == "not_found":
        return "Correctly said the documents don't answer this."
    if judgement is None:
        return "Answered from a labelled chunk with valid citations; the claims weren't judged."
    return "Answered from a labelled chunk, with valid citations and every claim supported."


def _list(chunk_ids: list[str]) -> str:
    return ", ".join(chunk_ids)
