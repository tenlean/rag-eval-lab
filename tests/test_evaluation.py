"""Tests for running the retrieval evaluation and saving results (R8.1, R8.3, R8.4)."""

import itertools
import json
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from helpers import make_settings

from rag_eval_lab.config import ChunkingSettings, IndexingSettings, RetrievalMode
from rag_eval_lab.dataset import (
    ChunkLabel,
    DatasetMeta,
    EvalDataset,
    EvalQuestion,
    QuestionType,
    save_questions,
)
from rag_eval_lab.evaluation import (
    ModeResult,
    RerankStage,
    RunResult,
    describe_run,
    evaluate_retrieval,
    git_state,
    save_run,
)
from rag_eval_lab.models import Chunk
from rag_eval_lab.retrieval import Hit, RetrievalResult

REPO_ROOT = Path(__file__).resolve().parent.parent
META = DatasetMeta(
    name="test", version=1, corpus="test", corpus_dir="x", chunking=ChunkingSettings()
)


def question(qid: str, qtype: QuestionType, relevant: list[str]) -> EvalQuestion:
    return EvalQuestion(
        id=qid,
        question=f"question {qid}",
        type=qtype,
        relevant_chunks=[ChunkLabel(chunk_id=c, text_sha256="-") for c in relevant],
        reference_answer="-",
    )


DATASET = EvalDataset(
    meta=META,
    questions=[
        question("q1", "factual", ["a"]),
        question("q2", "multi_chunk", ["b", "c"]),
        question("q3", "unanswerable", []),
    ],
)

# The same ranking in every mode: q1's answer is 2nd, q2's are 1st and 4th.
RANKINGS = {
    "question q1": ["x", "a", "y"],
    "question q2": ["b", "y", "z", "c"],
    "question q3": ["x", "y"],
}


class FakeSearcher:
    """Returns fixed rankings and records each request."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, RetrievalMode, int]] = []

    def retrieve(self, query: str, mode: RetrievalMode, k: int) -> RetrievalResult:
        self.requests.append((query, mode, k))
        hits = [
            Hit(rank=rank, score=1 / rank, chunk=_chunk(chunk_id))
            for rank, chunk_id in enumerate(RANKINGS[query][:k], start=1)
        ]
        return RetrievalResult(query=query, mode=mode, k=k, hits=hits)


def _chunk(chunk_id: str) -> Chunk:
    return Chunk(id=chunk_id, source="s", index=0, heading_path=(), start=0, end=1, text=chunk_id)


def ticking_clock(step_seconds: float = 0.001) -> Callable[[], float]:
    """A fake clock that advances by `step_seconds` every time it's read."""
    readings = itertools.count(0.0, step_seconds)
    return lambda: next(readings)


def run() -> list[ModeResult]:
    return evaluate_retrieval(DATASET, FakeSearcher(), ["vector"], [1, 3, 5], ticking_clock())


def test_run_averages_match_hand_computation() -> None:
    """R8.1: q1 hit at rank 2 (of 1 relevant); q2 hits at ranks 1 and 4 (of 2).

    recall@1 = (0 + 1/2) / 2 = 0.25    recall@3 = (1 + 1/2) / 2 = 0.75
    recall@5 = (1 + 1) / 2 = 1.0       MRR = (1/2 + 1) / 2 = 0.75
    nDCG@10: q1 = 1/log2(3) = 0.630930; q2 = (1 + 1/log2(5)) / (1 + 1/log2(3)) = 0.877215
    """
    overall = run()[0].overall

    assert overall.questions == 2
    assert overall.recall_at == {
        1: pytest.approx(0.25),
        3: pytest.approx(0.75),
        5: pytest.approx(1.0),
    }
    assert overall.mrr == pytest.approx(0.75)
    q2_ndcg = (1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert overall.ndcg_at_10 == pytest.approx((1 / math.log2(3) + q2_ndcg) / 2)


def test_unanswerable_questions_are_recorded_but_not_averaged() -> None:
    result = run()[0]

    assert result.unanswerable_questions == 1
    q3 = result.questions[2]
    assert q3.recall_at == {}
    assert q3.reciprocal_rank is None
    assert [r.chunk_id for r in q3.retrieved] == ["x", "y"]


def test_results_are_broken_down_by_question_type() -> None:
    by_type = run()[0].by_type

    assert set(by_type) == {"factual", "multi_chunk"}
    assert by_type["factual"].mrr == pytest.approx(0.5)
    assert by_type["multi_chunk"].recall_at[1] == pytest.approx(0.5)


def test_each_question_records_its_retrieval_and_first_hit() -> None:
    q1 = run()[0].questions[0]

    assert q1.relevant == ["a"]
    assert [r.chunk_id for r in q1.retrieved] == ["x", "a", "y"]
    assert q1.first_relevant_rank == 2


def test_every_mode_is_evaluated_to_depth_ten_or_the_largest_k() -> None:
    """R8.1: one pass per mode; nDCG@10 needs at least 10 results."""
    searcher = FakeSearcher()

    results = evaluate_retrieval(DATASET, searcher, ["vector", "bm25"], [1, 3, 5])

    assert [r.mode for r in results] == ["vector", "bm25"]
    assert {k for _, _, k in searcher.requests} == {10}
    assert len(searcher.requests) == 2 * (1 + 3)  # per mode: one warm-up, then 3 questions


def test_a_warm_up_query_runs_before_timing_starts() -> None:
    """R8.3: loading the model on the first query mustn't count as that question's latency."""
    searcher = FakeSearcher()
    readings: list[int] = []

    def clock() -> float:
        readings.append(len(searcher.requests))
        return 0.0

    evaluate_retrieval(DATASET, searcher, ["vector"], [1], clock)

    assert readings[0] == 1  # the first timing starts after one untimed request


def test_latency_is_recorded_per_question_and_in_total() -> None:
    """R8.3: each search is timed (here a fake clock ticks 1 ms per reading)."""
    result = run()[0]

    assert all(q.latency_ms == pytest.approx(1.0) for q in result.questions)
    assert result.total_latency_ms == pytest.approx(3.0)
    assert result.mean_latency_ms == pytest.approx(1.0)


def test_saved_run_records_config_commit_time_and_dataset(tmp_path: Path) -> None:
    """R8.4: a results file holds the settings, git commit, timestamp and dataset."""
    questions_path = tmp_path / "set-v1.jsonl"
    save_questions(questions_path, DATASET.questions)
    settings = make_settings(tmp_path / "index")
    timestamp = datetime(2026, 12, 8, 9, 30, 0, tzinfo=UTC)

    info = describe_run(settings, DATASET, questions_path, timestamp)
    path = save_run(RunResult(run=info, modes=run()), tmp_path / "runs")

    assert path.name.startswith("20261208T093000Z_")
    saved = RunResult.model_validate_json(path.read_text())
    assert saved.run.timestamp == timestamp
    assert saved.run.settings["embedding"]["model"] == "fake-model"
    assert saved.run.dataset.questions == 3
    assert saved.run.dataset.checked == 0
    assert len(saved.run.dataset.sha256) == 64
    assert saved.modes[0].overall.recall_at[3] == pytest.approx(0.75)
    assert json.loads(path.read_text())["run"]["git_commit"] == saved.run.git_commit


def test_git_state_inside_and_outside_a_repository(tmp_path: Path) -> None:
    commit, dirty = git_state(REPO_ROOT)
    assert commit is not None and len(commit) == 40
    assert isinstance(dirty, bool)

    assert git_state(tmp_path) == (None, None)


# --- Comparing with and without reranking (R5.2, R8.1) -----------------------


class PreferringReranker:
    """Scores the relevant chunks (a, b, c) 1.0 and everything else 0.0."""

    model_name = "test-reranker"
    device = "cpu"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [1.0 if text in {"a", "b", "c"} else 0.0 for text in texts]


STAGE = RerankStage(PreferringReranker(), candidates=30, indexing=IndexingSettings())


def run_with_rerank() -> list[ModeResult]:
    return evaluate_retrieval(
        DATASET, FakeSearcher(), ["vector"], [1, 3, 5], ticking_clock(), rerank_stage=STAGE
    )


def test_each_mode_is_reported_before_and_after_reranking() -> None:
    first, reranked = run_with_rerank()

    assert (first.label, reranked.label) == ("vector", "vector+rerank")
    assert (first.reranker, reranked.reranker) == (None, "test-reranker")
    assert first.candidates == reranked.candidates == 30


def test_reranked_metrics_match_hand_computation() -> None:
    """R8.1: the reranker moves q1's answer from rank 2 to 1, and q2's second answer
    from rank 4 to 2.

    recall@1 = (1 + 1/2) / 2 = 0.75    MRR = (1 + 1) / 2 = 1.0    nDCG@10 = 1.0
    """
    overall = run_with_rerank()[1].overall

    assert overall.recall_at[1] == pytest.approx(0.75)
    assert overall.recall_at[3] == pytest.approx(1.0)
    assert overall.mrr == pytest.approx(1.0)
    assert overall.ndcg_at_10 == pytest.approx(1.0)


def test_first_stage_metrics_are_unchanged_by_the_comparison() -> None:
    """Fetching N candidates instead of 10 mustn't change the first-stage numbers."""
    assert run_with_rerank()[0].overall == run()[0].overall


def test_both_variants_share_one_retrieval_per_question() -> None:
    """R5.2: the only difference between the variants is the reranking step."""
    searcher = FakeSearcher()

    evaluate_retrieval(DATASET, searcher, ["vector"], [1, 3, 5], rerank_stage=STAGE)

    assert len(searcher.requests) == 1 + 3  # one warm-up, then one per question
    assert {k for _, _, k in searcher.requests} == {30}


def test_candidate_recall_is_the_ceiling_for_reranking() -> None:
    first, reranked = run_with_rerank()

    assert first.candidate_recall == reranked.candidate_recall == pytest.approx(1.0)
    assert reranked.questions[2].candidate_recall is None  # q3 is unanswerable


def test_reranked_latency_includes_retrieval_and_reranking() -> None:
    """R8.3: the fake clock ticks 1 ms per reading: 1 ms retrieval, 1 ms rerank."""
    first, reranked = run_with_rerank()

    assert first.questions[0].latency_ms == pytest.approx(1.0)
    assert reranked.questions[0].latency_ms == pytest.approx(2.0)


def test_reranked_results_record_the_first_stage_rank() -> None:
    q1 = run_with_rerank()[1].questions[0]

    assert [(r.chunk_id, r.retrieval_rank) for r in q1.retrieved] == [
        ("a", 2),
        ("x", 1),
        ("y", 3),
    ]
