"""Tests for the terminal summary of an evaluation run."""

from datetime import UTC, datetime

from test_evaluation import DATASET, STAGE, FakeSearcher, ticking_clock

from rag_eval_lab.evaluation import evaluate_retrieval
from rag_eval_lab.runs import DatasetInfo, RunInfo, RunResult
from rag_eval_lab.summary import format_run


def make_run(checked: int) -> RunResult:
    modes = evaluate_retrieval(
        DATASET, FakeSearcher(), ["vector", "bm25"], [1, 3, 5], ticking_clock()
    )
    info = RunInfo(
        timestamp=datetime(2026, 12, 8, tzinfo=UTC),
        git_commit=None,
        git_dirty=None,
        dataset=DatasetInfo(
            path="x.jsonl", name="test", version=1, sha256="-", questions=3, checked=checked
        ),
        settings={},
    )
    return RunResult(run=info, modes=modes)


def test_summary_has_one_row_per_mode_with_every_metric() -> None:
    lines = format_run(make_run(checked=0), breakdown_k=3)

    assert lines[0] == (
        "Retrieval on test v1: 2 answerable questions scored (1 unanswerable not scored)."
    )
    header = lines[4].split()
    assert header == ["mode", "recall@1", "recall@3", "recall@5", "MRR", "nDCG@10", "ms/query"]
    assert lines[5].split()[:6] == ["vector", "0.250", "0.750", "1.000", "0.750", "0.754"]
    assert lines[6].split()[0] == "bm25"


def test_summary_reports_the_device_each_model_used() -> None:
    """Decision 010: latency means nothing without the device, so every run states it."""
    run = make_run(checked=0)
    with_gpu = run.model_copy(
        update={"run": run.run.model_copy(update={"devices": {"embedding": "cuda (Test GPU)"}})}
    )

    assert format_run(run, breakdown_k=3)[2] == "Devices: no neural model was needed."
    assert format_run(with_gpu, breakdown_k=3)[2] == "Devices: embedding on cuda (Test GPU)"


def test_summary_breaks_recall_down_by_question_type() -> None:
    lines = format_run(make_run(checked=0), breakdown_k=3)

    start = lines.index("recall@3 by question type:")
    assert lines[start + 1].split() == ["type", "n", "vector", "bm25"]
    assert lines[start + 2].split() == ["factual", "1", "1.000", "1.000"]
    assert lines[start + 3].split() == ["multi_chunk", "1", "0.500", "0.500"]


def test_provisional_warning_disappears_once_everything_is_checked() -> None:
    assert "provisional" in format_run(make_run(checked=2), breakdown_k=3)[1]
    assert format_run(make_run(checked=3), breakdown_k=3)[1] == "Labels checked by hand: 3/3."


def test_summary_shows_the_effect_of_reranking() -> None:
    """M4 acceptance: a with/without reranking comparison, with the ceiling and cost."""
    modes = evaluate_retrieval(
        DATASET, FakeSearcher(), ["vector"], [1, 3, 5], ticking_clock(), rerank_stage=STAGE
    )
    run = make_run(checked=3).model_copy(update={"modes": modes})

    lines = format_run(run, breakdown_k=3)

    assert [line.split()[0] for line in lines[5:7]] == ["vector", "vector+rerank"]
    start = lines.index("Effect of reranking the top 30 candidates with test-reranker:")
    assert lines[start + 1].split() == [
        "mode", "Δrecall@3", "ΔMRR", "ΔnDCG@10", "recall@30", "(ceiling)", "+ms/query",
    ]  # fmt: skip
    assert lines[start + 2].split() == ["vector", "+0.250", "+0.250", "+0.246", "1.000", "+1.0"]
