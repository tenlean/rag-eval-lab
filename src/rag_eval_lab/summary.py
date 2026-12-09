"""Plain-text summaries of evaluation runs and comparisons, for the terminal."""

from collections.abc import Callable
from typing import Literal, NamedTuple

from rag_eval_lab.answer_evaluation import (
    AnswerEvalResult,
    AnswerSummary,
    ModelInfo,
    QuestionOutcome,
)
from rag_eval_lab.config import Sampling
from rag_eval_lab.evaluation import ModeResult
from rag_eval_lab.failures import FAILURE_TYPES
from rag_eval_lab.runs import Comparison, RunResult


def format_run(result: RunResult, breakdown_k: int) -> list[str]:
    """One table of metrics per variant, the effect of reranking if it was compared,
    then recall@`breakdown_k` per question type."""
    modes = result.modes
    dataset = result.run.dataset
    ks = sorted(modes[0].overall.recall_at)
    lines = [
        f"Retrieval on {dataset.name} v{dataset.version}: "
        f"{modes[0].overall.questions} answerable questions scored "
        f"({modes[0].unanswerable_questions} unanswerable not scored).",
        _checked_line(dataset.checked, dataset.questions),
        _devices_line(result.run.devices),
        "",
    ]
    header = ["mode", *[f"recall@{k}" for k in ks], "MRR", "nDCG@10", "ms/query"]
    rows = [
        [
            mode.label,
            *[f"{mode.overall.recall_at[k]:.3f}" for k in ks],
            f"{mode.overall.mrr:.3f}",
            f"{mode.overall.ndcg_at_10:.3f}",
            f"{mode.mean_latency_ms:.1f}",
        ]
        for mode in modes
    ]
    lines += _table(header, rows)
    lines += _rerank_effect(modes, breakdown_k)
    lines += ["", f"recall@{breakdown_k} by question type:"]
    lines += _table(["type", "n", *[mode.label for mode in modes]], _type_rows(modes, breakdown_k))
    return lines


def format_answers(result: AnswerEvalResult) -> list[str]:
    """Answer metrics, then failures by type with their question ids, then latency and cost."""
    summary = result.summary
    lines = [
        f"Answers from {pipeline_description(result)}, {summary.questions} questions:",
        judge_line(result),
        f"Sampling: {sampling_description(result)}.",
        *gpu_lines(result),
        "",
    ]
    cited = f"{summary.citations} citations"
    if summary.uncited_answers:
        cited += f"; {summary.uncited_answers} answer(s) cite nothing"
    rows = [
        ("answered", str(summary.answered), ""),
        ("said not found", str(summary.abstained), ""),
        ("citation validity", _score(summary.citation_validity), f"({cited})"),
        ("faithfulness", _score(summary.faithfulness), f"({summary.judged_answers} judged)"),
        ("abstention precision", _score(summary.abstention_precision), ""),
        ("abstention recall", _score(summary.abstention_recall), ""),
    ]
    lines += [f"{name:<21}{value:>6}  {note}".rstrip() for name, value, note in rows]

    outcome = f"{summary.passed} passed"
    if summary.errors:
        outcome += f", {summary.errors} not answered"
    lines += ["", f"Failures: {summary.failed} of {summary.questions} questions ({outcome}):"]
    by_type = _ids_by_failure(result.questions)
    lines += [
        f"{failure:<18}{summary.failures[failure]:>3}  {', '.join(by_type[failure])}".rstrip()
        for failure in FAILURE_TYPES
    ]
    lines += _error_lines(result.questions)

    lines += ["", *cost_lines(result)]
    return lines


def pipeline_description(result: AnswerEvalResult) -> str:
    """e.g. "qwen3:8b via ollama (hybrid, k=5, reranked by some/model)"."""
    rerank = f", reranked by {result.reranker}" if result.reranker else ", not reranked"
    return f"{result.answer_model.label} ({result.mode}, k={result.k}{rerank})"


def judge_line(result: AnswerEvalResult) -> str:
    """Which model judged faithfulness, and a warning if it also wrote the answers (R11.4)."""
    line = f"Faithfulness judged by {result.judge.label}."
    if result.judge_is_answer_model:
        line += " It also wrote the answers, so it may judge them too kindly."
    return line


def sampling_description(result: AnswerEvalResult) -> str:
    """e.g. "temperature 0, seed 42 for the answers and the judge", so a reader knows
    whether a rerun should give the same results."""
    answers = _sampling(result.answer_model.sampling)
    judge = _sampling(result.judge.sampling)
    if answers == judge:
        return f"{answers} for the answers and the judge"
    return f"{answers} for the answers, {judge} for the judge"


def gpu_lines(result: AnswerEvalResult) -> list[str]:
    """How much of each local model was in GPU memory, e.g. "GPU memory: answers
    qwen3:8b 5.6 of 6.6 GB (85%); judge ...". Empty when neither model is local."""
    parts = [
        f"{role} {info.model} {_gpu(info)}"
        for role, info in (("answers", result.answer_model), ("judge", result.judge))
        if info.gpu is not None
    ]
    return [f"GPU memory: {'; '.join(parts)}."] if parts else []


def _gpu(info: ModelInfo) -> str:
    if info.gpu is None:
        return "unknown"
    gpu = info.gpu
    return f"{gpu.gpu_bytes / 1e9:.1f} of {gpu.size_bytes / 1e9:.1f} GB ({gpu.share:.0%})"


def _gpu_mismatches(a: AnswerEvalResult, b: AnswerEvalResult) -> list[str]:
    """A warning when the same model in the same role had a different share of GPU
    memory on each side: its replies may then differ for that reason alone."""
    warnings = []
    for role, info_a, info_b in (
        ("answer model", a.answer_model, b.answer_model),
        ("judge", a.judge, b.judge),
    ):
        if info_a.label != info_b.label or info_a.gpu is None or info_b.gpu is None:
            continue
        share_a, share_b = f"{info_a.gpu.share:.0%}", f"{info_b.gpu.share:.0%}"
        if share_a != share_b:
            warnings.append(
                f"The {role} {info_a.model} had {share_a} of its memory on the GPU for A "
                f"and {share_b} for B, so a few of its replies may differ for that reason alone."
            )
    return warnings


def _sampling(sampling: Sampling) -> str:
    if sampling == Sampling():
        return "the model's defaults (reruns may differ)"
    temperature = (
        "default temperature"
        if sampling.temperature is None
        else (f"temperature {sampling.temperature:g}")
    )
    seed = "no seed" if sampling.seed is None else f"seed {sampling.seed}"
    return f"{temperature}, {seed}"


def cost_lines(result: AnswerEvalResult) -> list[str]:
    summary = result.summary
    return [
        f"Latency: {summary.mean_latency_ms / 1000:.1f} s per question (retrieval "
        f"{summary.mean_retrieval_ms / 1000:.2f} s, answer {summary.mean_generation_ms / 1000:.1f}"
        f" s, judge {summary.mean_judge_ms / 1000:.1f} s per judged answer), "
        f"{summary.total_latency_ms / 60_000:.1f} min in total.",
        f"Tokens: answers {summary.answer_input_tokens:,} in, {summary.answer_output_tokens:,} "
        f"out; judge {summary.judge_input_tokens:,} in, {summary.judge_output_tokens:,} out.",
        f"Cost: {_cost(summary.total_cost_usd)} (answers {_cost(summary.answer_cost_usd)}, "
        f"judge {_cost(summary.judge_cost_usd)})."
        + (" A model has no prices in rag.toml." if summary.total_cost_usd is None else ""),
    ]


def format_comparison(comparison: Comparison) -> list[str]:
    """Every metric and failure count of two runs side by side, with B minus A (R8.5).

    Retrieval rows are for the retrieval each side's answers used (its mode,
    reranked or not), so they line up with the answer rows below them.
    """
    a, b = comparison.runs
    answers_a, answers_b = a.answers, b.answers
    if answers_a is None or answers_b is None:
        raise ValueError("A comparison needs answer results on both sides")
    dataset = a.run.dataset
    lines = [
        f"Comparing on {dataset.name} v{dataset.version}, the same "
        f"{dataset.questions} questions for both:",
        f"  A  {comparison.configs[0]}: {pipeline_description(answers_a)}",
        f"  B  {comparison.configs[1]}: {pipeline_description(answers_b)}",
    ]
    if answers_a.judge.label == answers_b.judge.label:
        line = f"Faithfulness judged by {answers_a.judge.label} for both."
        own = [side for side, r in (("A", answers_a), ("B", answers_b)) if r.judge_is_answer_model]
        if own:
            line += (
                f" It also wrote the answers for {' and '.join(own)}, "
                "so it may judge them too kindly."
            )
        lines.append(line)
    else:
        lines += [
            f"Faithfulness judged by {answers_a.judge.label} for A and "
            f"{answers_b.judge.label} for B.",
            "The judges differ, so the faithfulness scores aren't directly comparable.",
        ]
    sampling_a, sampling_b = sampling_description(answers_a), sampling_description(answers_b)
    if sampling_a == sampling_b:
        lines.append(f"Sampling: {sampling_a}, on both sides.")
    else:
        lines += [f"Sampling for A: {sampling_a}.", f"Sampling for B: {sampling_b}."]
    lines += [
        f"{side}: {line}"
        for side, r in (("A", answers_a), ("B", answers_b))
        for line in gpu_lines(r)
    ]
    lines += _gpu_mismatches(answers_a, answers_b)
    lines.append("")

    rows = [
        *retrieval_rows([pipeline_mode(a), pipeline_mode(b)]),
        *answer_rows([answers_a.summary, answers_b.summary]),
    ]
    lines += _table(["metric", "A", "B", "B-A"], [_comparison_row(row) for row in rows])
    return lines


Value = float | int | None
Kind = Literal["score", "count", "seconds", "usd"]


class MetricRow(NamedTuple):
    """One metric for one or more runs, side by side."""

    name: str
    values: list[Value]
    kind: Kind


def pipeline_mode(run: RunResult) -> ModeResult | None:
    """The retrieval variant the run's answers were made from, if the run measured it."""
    answers = run.answers
    if answers is None:
        return None
    reranked = answers.reranker is not None
    return next(
        (m for m in run.modes if m.mode == answers.mode and (m.reranker is not None) == reranked),
        None,
    )


def retrieval_rows(modes: list[ModeResult | None]) -> list[MetricRow]:
    """recall@k, MRR and nDCG@10 per run; none unless every run measured its variant."""
    present = [mode for mode in modes if mode is not None]
    if len(present) < len(modes) or not present:
        return []
    rows = [
        MetricRow(f"recall@{k}", [m.overall.recall_at.get(k) for m in present], "score")
        for k in sorted(present[0].overall.recall_at)
    ]
    rows += [
        MetricRow("MRR", [m.overall.mrr for m in present], "score"),
        MetricRow("nDCG@10", [m.overall.ndcg_at_10 for m in present], "score"),
    ]
    return rows


def answer_rows(summaries: list[AnswerSummary]) -> list[MetricRow]:
    """Every answer metric, failure count, latency, token and cost figure, per run."""

    def row(name: str, kind: Kind, value: Callable[[AnswerSummary], Value]) -> MetricRow:
        return MetricRow(name, [value(summary) for summary in summaries], kind)

    return [
        row("answered", "count", lambda s: s.answered),
        row("said not found", "count", lambda s: s.abstained),
        row("citation validity", "score", lambda s: s.citation_validity),
        row("faithfulness", "score", lambda s: s.faithfulness),
        row("abstention precision", "score", lambda s: s.abstention_precision),
        row("abstention recall", "score", lambda s: s.abstention_recall),
        row("passed", "count", lambda s: s.passed),
        row("failed", "count", lambda s: s.failed),
        *[MetricRow(f"  {f}", [s.failures[f] for s in summaries], "count") for f in FAILURE_TYPES],
        row("not answered (errors)", "count", lambda s: s.errors),
        row("s per question", "seconds", lambda s: s.mean_latency_ms / 1000),
        row("answer tokens in", "count", lambda s: s.answer_input_tokens),
        row("answer tokens out", "count", lambda s: s.answer_output_tokens),
        row("judge tokens in", "count", lambda s: s.judge_input_tokens),
        row("judge tokens out", "count", lambda s: s.judge_output_tokens),
        row("cost (USD)", "usd", lambda s: s.total_cost_usd),
    ]


def _comparison_row(row: MetricRow) -> list[str]:
    a, b = row.values
    return [
        row.name,
        format_value(a, row.kind),
        format_value(b, row.kind),
        difference(a, b, row.kind),
    ]


def format_value(value: Value, kind: Kind) -> str:
    if value is None:
        return "n/a"
    if kind == "count":
        return f"{value:,}"
    if kind == "seconds":
        return f"{value:.1f}"
    if kind == "usd":
        return f"{value:.4f}"
    return f"{value:.3f}"


def difference(a: Value, b: Value, kind: Kind) -> str:
    """b - a with a sign, or "" if either is unknown."""
    if a is None or b is None:
        return ""
    value = b - a
    if kind == "count":
        return f"{int(value):+,}"
    if kind == "seconds":
        return f"{value:+.1f}"
    if kind == "usd":
        return f"{value:+.4f}"
    return _signed(value)


def _ids_by_failure(questions: list[QuestionOutcome]) -> dict[str, list[str]]:
    ids: dict[str, list[str]] = {failure: [] for failure in FAILURE_TYPES}
    for question in questions:
        if question.classification and question.classification.failure:
            ids[question.classification.failure].append(question.question_id)
    return ids


def _error_lines(questions: list[QuestionOutcome]) -> list[str]:
    lines = []
    for question in questions:
        if question.error:
            lines.append(f"Not answered, {question.question_id}: {question.error}")
        if question.judge_error:
            lines.append(f"Not judged, {question.question_id}: {question.judge_error}")
    return ["", *lines] if lines else []


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _cost(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def _rerank_effect(modes: list[ModeResult], k: int) -> list[str]:
    """For each mode reranking was compared on: reranked minus first stage, plus the
    ceiling (recall over all N candidates) and the added latency."""
    reranked = {mode.mode: mode for mode in modes if mode.reranker is not None}
    if not reranked:
        return []
    first = {mode.mode: mode for mode in modes if mode.reranker is None}
    any_reranked = next(iter(reranked.values()))
    n = any_reranked.candidates
    rows = []
    for name, after in reranked.items():
        before = first[name]
        rows.append(
            [
                name,
                _signed(after.overall.recall_at[k] - before.overall.recall_at[k]),
                _signed(after.overall.mrr - before.overall.mrr),
                _signed(after.overall.ndcg_at_10 - before.overall.ndcg_at_10),
                f"{after.candidate_recall or 0.0:.3f}",
                f"+{after.mean_latency_ms - before.mean_latency_ms:.1f}",
            ]
        )
    header = [
        "mode", f"Δrecall@{k}", "ΔMRR", "ΔnDCG@10", f"recall@{n} (ceiling)", "+ms/query",
    ]  # fmt: skip
    return [
        "",
        f"Effect of reranking the top {n} candidates with {any_reranked.reranker}:",
        *_table(header, rows),
    ]


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _checked_line(checked: int, total: int) -> str:
    line = f"Labels checked by hand: {checked}/{total}."
    if checked < total:
        line += " Results are provisional until every label is checked (`rag review`)."
    return line


def _devices_line(devices: dict[str, str]) -> str:
    if not devices:
        return "Devices: no neural model was needed."
    return "Devices: " + ", ".join(f"{model} on {device}" for model, device in devices.items())


def _type_rows(modes: list[ModeResult], k: int) -> list[list[str]]:
    types = list(modes[0].by_type)
    return [
        [
            question_type,
            str(modes[0].by_type[question_type].questions),
            *[f"{mode.by_type[question_type].recall_at[k]:.3f}" for mode in modes],
        ]
        for question_type in types
    ]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Left-align the first column, right-align the rest."""
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]

    def format_row(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = [cell.rjust(width) for cell, width in zip(cells[1:], widths[1:], strict=True)]
        return "  ".join([first, *rest])

    return [format_row(header), *[format_row(row) for row in rows]]
