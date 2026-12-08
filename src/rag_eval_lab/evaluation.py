"""Evaluate retrieval over the labelled question set (R8.1, R8.3, R8.4).

For each retrieval mode, every question is searched once to the depth of the
largest k (at least 10, for nDCG@10). Each answerable question is scored with
recall@k, reciprocal rank and nDCG@10. Unanswerable questions are searched and
recorded too, but have no relevant chunks, so they're left out of the
averages; M6 scores them for abstention.

A run is saved as one JSON file holding everything needed to compare runs
later: the full settings, the git commit, a timestamp, which dataset was used,
and every question's retrieved chunks.
"""

import hashlib
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.config import RetrievalMode, Settings, SingleRetrievalMode
from rag_eval_lab.dataset import EvalDataset, EvalQuestion, QuestionType
from rag_eval_lab.files import write_atomically
from rag_eval_lab.metrics import (
    first_relevant_rank,
    mean,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval_lab.retrieval import RetrievalResult

NDCG_K = 10


class Searcher(Protocol):
    """Anything that retrieves ranked chunks for a query; SearchIndex in practice."""

    def retrieve(self, query: str, mode: RetrievalMode, k: int) -> RetrievalResult: ...


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    rank: int
    chunk_id: str
    score: float
    component_ranks: dict[SingleRetrievalMode, int] = {}


class QuestionResult(BaseModel):
    """How retrieval did on one question in one mode."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    type: QuestionType
    relevant: list[str]
    retrieved: list[RetrievedChunk]
    first_relevant_rank: int | None
    recall_at: dict[int, float]
    """recall@k for each configured k. Empty for unanswerable questions."""
    reciprocal_rank: float | None
    ndcg_at_10: float | None
    latency_ms: float


class MetricSummary(BaseModel):
    """Averages over a group of answerable questions."""

    model_config = ConfigDict(frozen=True)

    questions: int
    recall_at: dict[int, float]
    mrr: float
    ndcg_at_10: float


class ModeResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: RetrievalMode
    overall: MetricSummary
    by_type: dict[QuestionType, MetricSummary]
    unanswerable_questions: int
    mean_latency_ms: float
    total_latency_ms: float
    questions: list[QuestionResult]


class DatasetInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    name: str
    version: int
    sha256: str
    """Hash of the questions file, so a run can be tied to the exact labels used."""
    questions: int
    checked: int


class RunInfo(BaseModel):
    """What a run was made with (R8.4)."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    git_commit: str | None
    git_dirty: bool | None
    """True if there were uncommitted changes, so the commit alone doesn't describe the code."""
    dataset: DatasetInfo
    devices: dict[str, str] = {}
    """Where each neural model ran, e.g. {"embedding": "cuda (NVIDIA GeForce RTX 2070 SUPER)"}.
    Latency depends on it; models that weren't needed aren't listed."""
    settings: dict[str, Any]


class RunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    run: RunInfo
    modes: list[ModeResult]


def evaluate_retrieval(
    dataset: EvalDataset,
    searcher: Searcher,
    modes: list[RetrievalMode],
    ks: list[int],
    clock: Callable[[], float] = time.perf_counter,
) -> list[ModeResult]:
    """Search every question in every mode and score the answerable ones."""
    depth = max([*ks, NDCG_K])
    results = []
    for mode in modes:
        if dataset.questions:
            # One untimed query first, so one-time costs (loading the embedding model)
            # aren't counted as the latency of whichever question happens to be first.
            searcher.retrieve(dataset.questions[0].question, mode, depth)
        question_results = [
            _evaluate_question(question, searcher, mode, depth, ks, clock)
            for question in dataset.questions
        ]
        results.append(_summarize_mode(mode, question_results, ks))
    return results


def _evaluate_question(
    question: EvalQuestion,
    searcher: Searcher,
    mode: RetrievalMode,
    depth: int,
    ks: list[int],
    clock: Callable[[], float],
) -> QuestionResult:
    start = clock()
    result = searcher.retrieve(question.question, mode, depth)
    latency_ms = (clock() - start) * 1000
    retrieved_ids = [hit.chunk.id for hit in result.hits]
    relevant = question.relevant_ids
    answerable = question.answerable
    return QuestionResult(
        question_id=question.id,
        type=question.type,
        relevant=sorted(relevant),
        retrieved=[
            RetrievedChunk(
                rank=hit.rank,
                chunk_id=hit.chunk.id,
                score=hit.score,
                component_ranks=hit.component_ranks,
            )
            for hit in result.hits
        ],
        first_relevant_rank=first_relevant_rank(retrieved_ids, relevant),
        recall_at={k: recall_at_k(retrieved_ids, relevant, k) for k in ks} if answerable else {},
        reciprocal_rank=reciprocal_rank(retrieved_ids, relevant) if answerable else None,
        ndcg_at_10=ndcg_at_k(retrieved_ids, relevant, NDCG_K) if answerable else None,
        latency_ms=latency_ms,
    )


def _summarize_mode(
    mode: RetrievalMode, questions: list[QuestionResult], ks: list[int]
) -> ModeResult:
    answerable = [q for q in questions if q.type != "unanswerable"]
    types = sorted({q.type for q in answerable})
    latencies = [q.latency_ms for q in questions]
    return ModeResult(
        mode=mode,
        overall=_summarize(answerable, ks),
        by_type={t: _summarize([q for q in answerable if q.type == t], ks) for t in types},
        unanswerable_questions=len(questions) - len(answerable),
        mean_latency_ms=mean(latencies),
        total_latency_ms=sum(latencies),
        questions=questions,
    )


def _summarize(questions: list[QuestionResult], ks: list[int]) -> MetricSummary:
    """Macro-average: every question counts equally."""
    return MetricSummary(
        questions=len(questions),
        recall_at={k: mean([q.recall_at[k] for q in questions]) for k in ks},
        mrr=mean([q.reciprocal_rank or 0.0 for q in questions]),
        ndcg_at_10=mean([q.ndcg_at_10 or 0.0 for q in questions]),
    )


def describe_run(
    settings: Settings,
    dataset: EvalDataset,
    questions_path: Path,
    timestamp: datetime,
    devices: dict[str, str] | None = None,
) -> RunInfo:
    commit, dirty = git_state(Path.cwd())
    return RunInfo(
        timestamp=timestamp,
        git_commit=commit,
        git_dirty=dirty,
        dataset=DatasetInfo(
            path=questions_path.as_posix(),
            name=dataset.meta.name,
            version=dataset.meta.version,
            sha256=hashlib.sha256(questions_path.read_bytes()).hexdigest(),
            questions=len(dataset.questions),
            checked=dataset.checked_count,
        ),
        devices=devices or {},
        settings=settings.model_dump(mode="json"),
    )


def git_state(directory: Path) -> tuple[str | None, bool | None]:
    """The current commit and whether there are uncommitted changes, or (None, None)
    outside a git repository."""
    try:
        commit = _git(directory, "rev-parse", "HEAD")
        status = _git(directory, "status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status)


def _git(directory: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=directory, capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def save_run(result: RunResult, runs_dir: Path) -> Path:
    """Write `<UTC timestamp>_<short commit>.json` into `runs_dir`."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = result.run.timestamp.strftime("%Y%m%dT%H%M%SZ")
    commit = (result.run.git_commit or "nogit")[:7]
    path = runs_dir / f"{stamp}_{commit}.json"
    write_atomically(path, result.model_dump_json(indent=2) + "\n")
    return path
