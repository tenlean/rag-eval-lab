"""Answer metrics for a whole run (R8.2).

- Citation validity: the share of citations that point at a chunk the model
  was actually given.
- Faithfulness: the mean, over judged answers, of the share of each answer's
  claims that its cited chunks support.
- Abstention precision: of the questions the system said "not found" to, the
  share that really can't be answered from the documents.
- Abstention recall: of the questions that can't be answered, the share the
  system said "not found" to.

Each returns None when it is undefined (nothing to divide by), which reports
show as "n/a" rather than a misleading 0 or 1.
"""

from collections.abc import Sequence

from rag_eval_lab.answering import Answer
from rag_eval_lab.judging import Judgement


def citation_validity(answers: Sequence[Answer]) -> float | None:
    """Valid citations / all citations, counting each distinct chunk once per answer.

    Example: one answer cites 3 chunks, another cites 1 it was never given → 3/4.
    """
    citations = [citation for answer in answers for citation in answer.citations]
    if not citations:
        return None
    return sum(citation.valid for citation in citations) / len(citations)


def mean_faithfulness(judgements: Sequence[Judgement]) -> float | None:
    """Macro-average: every answer counts equally, however many claims it makes."""
    scores = [j.faithfulness for j in judgements if j.faithfulness is not None]
    return sum(scores) / len(scores) if scores else None


def abstention_precision(answerable: Sequence[bool], abstained: Sequence[bool]) -> float | None:
    """Of the questions abstained on, the share that were unanswerable.

    Low precision means the system gives up on questions it could have answered.
    """
    pairs = list(zip(answerable, abstained, strict=True))
    abstentions = [can_answer for can_answer, gave_up in pairs if gave_up]
    if not abstentions:
        return None
    return abstentions.count(False) / len(abstentions)


def abstention_recall(answerable: Sequence[bool], abstained: Sequence[bool]) -> float | None:
    """Of the unanswerable questions, the share abstained on.

    Low recall means the system makes up answers the documents don't contain.
    """
    pairs = list(zip(answerable, abstained, strict=True))
    unanswerable = [gave_up for can_answer, gave_up in pairs if not can_answer]
    if not unanswerable:
        return None
    return unanswerable.count(True) / len(unanswerable)
