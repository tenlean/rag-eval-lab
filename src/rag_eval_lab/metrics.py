"""Retrieval metrics for one question (R8.1).

Each function takes the retrieved chunk IDs, best first, and the set of chunk
IDs labelled as containing the answer. Relevance is binary: a chunk either
contains the answer or it doesn't. Scores for a whole run are the mean over
answerable questions. See docs/decisions/008-retrieval-metrics.md.
"""

import math
from collections.abc import Collection, Sequence

NDCG_K = 10
"""nDCG is reported at this cut-off, so evaluation always retrieves at least this deep."""


def recall_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float:
    """The fraction of relevant chunks that appear in the top k.

    Example: 4 relevant chunks, 2 of them in the top 3 → recall@3 = 0.5.
    """
    _require_relevant(relevant)
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def first_relevant_rank(retrieved: Sequence[str], relevant: Collection[str]) -> int | None:
    """The 1-based rank of the first relevant chunk, or None if none was retrieved."""
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return rank
    return None


def reciprocal_rank(retrieved: Sequence[str], relevant: Collection[str]) -> float:
    """1 / rank of the first relevant chunk, or 0 if none was retrieved.

    Averaged over questions this is MRR: 1.0 means the first result was always
    right, 0.5 means it was typically second.
    """
    _require_relevant(relevant)
    rank = first_relevant_rank(retrieved, relevant)
    return 0.0 if rank is None else 1 / rank


def ndcg_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Normalized discounted cumulative gain over the top k, with binary relevance.

    Each relevant chunk at rank r earns 1 / log2(r + 1), so hits near the top
    count more. The total is divided by the best possible total (all relevant
    chunks ranked first), giving a score from 0 to 1.
    """
    _require_relevant(relevant)
    gain = sum(
        _discount(rank)
        for rank, chunk_id in enumerate(retrieved[:k], start=1)
        if chunk_id in relevant
    )
    ideal = sum(_discount(rank) for rank in range(1, min(len(relevant), k) + 1))
    return gain / ideal


def mean(values: Sequence[float]) -> float:
    """The average, or 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def _discount(rank: int) -> float:
    return 1 / math.log2(rank + 1)


def _require_relevant(relevant: Collection[str]) -> None:
    if not relevant:
        raise ValueError("Retrieval metrics need at least one relevant chunk")
