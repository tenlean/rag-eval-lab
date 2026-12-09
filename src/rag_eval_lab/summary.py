"""Plain-text summary of an evaluation run, for the terminal."""

from rag_eval_lab.answer_evaluation import AnswerEvalResult, QuestionOutcome
from rag_eval_lab.evaluation import ModeResult
from rag_eval_lab.failures import FAILURE_TYPES
from rag_eval_lab.runs import RunResult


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
