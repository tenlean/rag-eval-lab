"""Plain-text summary of an evaluation run, for the terminal."""

from rag_eval_lab.evaluation import ModeResult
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
