"""Evaluate retrieval over the labelled question set (R8.1, R8.3, R8.4).

For each retrieval mode, every question is searched once to the depth of the
largest k (at least 10, for nDCG@10), or to the reranker's N candidates if
reranking is compared. Each answerable question is scored with recall@k,
reciprocal rank and nDCG@10. Unanswerable questions are searched and recorded
too, but have no relevant chunks, so they're left out of the averages; M6
scores them for abstention.

With a reranker, each mode is reported twice from the *same* candidate list:
the first-stage top 10, and the reranked top 10. So the only difference
between the two is the reranking step (R5.2, R8.1).

A run is saved as one JSON file holding everything needed to compare runs
later: the full settings, the git commit, a timestamp, which dataset was used,
and every question's retrieved chunks.
"""

import hashlib
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.config import IndexingSettings, RetrievalMode, Settings, SingleRetrievalMode
from rag_eval_lab.dataset import EvalDataset, EvalQuestion, QuestionType
from rag_eval_lab.files import write_atomically
from rag_eval_lab.metrics import (
    NDCG_K,
    first_relevant_rank,
    mean,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval_lab.reranking import Reranker, rerank
from rag_eval_lab.retrieval import RetrievalResult, Searcher


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    rank: int
    chunk_id: str
    score: float
    component_ranks: dict[SingleRetrievalMode, int] = {}
    retrieval_rank: int | None = None
    """Reranked results only: the rank the first stage gave this chunk."""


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
    candidate_recall: float | None = None
    """When reranking is compared: recall over all N first-stage candidates, the
    most that reranking could achieve. None for unanswerable questions."""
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
    reranker: str | None = None
    """The reranking model, for the reranked variant of a mode."""
    candidates: int | None = None
    """When reranking is compared: how many first-stage candidates (N) were fetched."""
    candidate_recall: float | None = None
    """Mean recall over the N candidates: the ceiling for any reranker."""
    overall: MetricSummary
    by_type: dict[QuestionType, MetricSummary]
    unanswerable_questions: int
    mean_latency_ms: float
    total_latency_ms: float
    questions: list[QuestionResult]

    @property
    def label(self) -> str:
        """e.g. "hybrid" or "hybrid+rerank"."""
        return self.mode if self.reranker is None else f"{self.mode}+rerank"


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


@dataclass(frozen=True)
class RerankStage:
    """What to compare against the first stage: a reranker over N candidates."""

    reranker: Reranker
    candidates: int
    indexing: IndexingSettings


def evaluate_retrieval(
    dataset: EvalDataset,
    searcher: Searcher,
    modes: list[RetrievalMode],
    ks: list[int],
    clock: Callable[[], float] = time.perf_counter,
    rerank_stage: RerankStage | None = None,
) -> list[ModeResult]:
    """Search every question in every mode and score the answerable ones.

    With `rerank_stage`, each mode yields two results, first stage then reranked,
    both computed from one retrieval per question.
    """
    depth = max([*ks, NDCG_K])
    fetch = depth if rerank_stage is None else max(depth, rerank_stage.candidates)
    results = []
    for mode in modes:
        _warm_up(dataset, searcher, mode, fetch, depth, rerank_stage)
        first_stage: list[QuestionResult] = []
        reranked: list[QuestionResult] = []
        for question in dataset.questions:
            start = clock()
            candidates = searcher.retrieve(question.question, mode, fetch)
            retrieval_ms = (clock() - start) * 1000
            ceiling = _candidate_recall(question, candidates) if rerank_stage else None
            top = candidates.model_copy(update={"hits": candidates.hits[:depth], "k": depth})
            first_stage.append(_score_question(question, top, ks, retrieval_ms, ceiling))
            if rerank_stage is not None:
                start = clock()
                result = rerank(candidates, rerank_stage.reranker, depth, rerank_stage.indexing)
                rerank_ms = (clock() - start) * 1000
                reranked.append(
                    _score_question(question, result, ks, retrieval_ms + rerank_ms, ceiling)
                )
        results.append(_summarize_mode(mode, first_stage, ks, rerank_stage, reranked=False))
        if rerank_stage is not None:
            results.append(_summarize_mode(mode, reranked, ks, rerank_stage, reranked=True))
    return results


def _warm_up(
    dataset: EvalDataset,
    searcher: Searcher,
    mode: RetrievalMode,
    fetch: int,
    depth: int,
    rerank_stage: RerankStage | None,
) -> None:
    """One untimed query (and rerank) first, so one-time costs such as loading a model
    aren't counted as the latency of whichever question happens to be first."""
    if not dataset.questions:
        return
    candidates = searcher.retrieve(dataset.questions[0].question, mode, fetch)
    if rerank_stage is not None:
        rerank(candidates, rerank_stage.reranker, depth, rerank_stage.indexing)


def _candidate_recall(question: EvalQuestion, candidates: RetrievalResult) -> float | None:
    if not question.answerable:
        return None
    ids = [hit.chunk.id for hit in candidates.hits]
    return recall_at_k(ids, question.relevant_ids, len(ids))


def _score_question(
    question: EvalQuestion,
    result: RetrievalResult,
    ks: list[int],
    latency_ms: float,
    candidate_recall: float | None,
) -> QuestionResult:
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
                retrieval_rank=hit.retrieval_rank,
            )
            for hit in result.hits
        ],
        first_relevant_rank=first_relevant_rank(retrieved_ids, relevant),
        recall_at={k: recall_at_k(retrieved_ids, relevant, k) for k in ks} if answerable else {},
        reciprocal_rank=reciprocal_rank(retrieved_ids, relevant) if answerable else None,
        ndcg_at_10=ndcg_at_k(retrieved_ids, relevant, NDCG_K) if answerable else None,
        candidate_recall=candidate_recall,
        latency_ms=latency_ms,
    )


def _summarize_mode(
    mode: RetrievalMode,
    questions: list[QuestionResult],
    ks: list[int],
    rerank_stage: RerankStage | None,
    reranked: bool,
) -> ModeResult:
    answerable = [q for q in questions if q.type != "unanswerable"]
    types = sorted({q.type for q in answerable})
    latencies = [q.latency_ms for q in questions]
    return ModeResult(
        mode=mode,
        reranker=rerank_stage.reranker.model_name if rerank_stage and reranked else None,
        candidates=rerank_stage.candidates if rerank_stage else None,
        candidate_recall=(
            mean([q.candidate_recall or 0.0 for q in answerable]) if rerank_stage else None
        ),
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
