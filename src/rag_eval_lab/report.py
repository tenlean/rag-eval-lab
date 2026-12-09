"""A self-contained HTML failure report built from a results file (R9.2).

`render_report` turns a saved run, or a comparison of two runs, into one HTML
page: the setup, a summary table, the count per failure type, reranking before
and after, and a card for every failed question showing what was expected,
what was retrieved, the answer and why the question failed.

The page has its styles inline and no scripts or external links, so it opens
offline and can be published as it is. It never shows local paths or machine
details: config paths are shown relative, and devices aren't listed. Chunk
text isn't in results files, so it is read from the index at report time, and
a chunk whose text no longer matches what the model saw is marked. See
docs/decisions/017-html-report.md.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape
from pydantic import ValidationError

from rag_eval_lab.answer_evaluation import AnswerEvalResult, QuestionOutcome
from rag_eval_lab.answering import CITATION_PATTERN, Answer
from rag_eval_lab.evaluation import ModeResult
from rag_eval_lab.failures import FAILURE_MEANINGS, FAILURE_TYPES, FailureType
from rag_eval_lab.ingest import load_chunks
from rag_eval_lab.runs import Comparison, RunResult
from rag_eval_lab.summary import (
    answer_rows,
    difference,
    format_value,
    pipeline_mode,
    retrieval_rows,
    sampling_description,
)


class ReportError(Exception):
    """The results file is missing or isn't a saved run or comparison."""


ChunkTexts = dict[str, str]
"""Chunk id to text, from the index."""


@dataclass(frozen=True)
class Segment:
    """A piece of an answer: plain text, or a citation of one or more chunks."""

    text: str
    citations: list[tuple[str, bool]] = field(default_factory=list)
    """(chunk id, valid) for each chunk a citation names; empty for plain text."""


@dataclass(frozen=True)
class ExpectedChunk:
    chunk_id: str
    candidate_rank: int | None
    """Its first-stage rank among the candidates, or None if it wasn't one."""
    given_rank: int | None
    """Its rank among the chunks given to the model, or None if it wasn't given."""
    text: str | None


@dataclass(frozen=True)
class RetrievedRow:
    rank: int
    chunk_id: str
    score: float
    first_stage_rank: int | None
    expected: bool
    cited: bool
    text: str | None
    changed: bool
    """The index's text differs from what the model saw."""


@dataclass(frozen=True)
class Claim:
    claim: str
    reason: str
    supported: bool


@dataclass(frozen=True)
class Card:
    """One question that failed or couldn't be answered."""

    anchor: str
    outcome: QuestionOutcome
    status: str
    """Its primary failure type, or "not answered"."""
    reason: str
    other_problems: list[str]
    expected: list[ExpectedChunk]
    retrieved: list[RetrievedRow]
    answer_status: str | None
    answer: list[Segment]
    claims: list[Claim]
    judge_note: str | None


@dataclass(frozen=True)
class Side:
    """One run: the only one in a report of a run, or A or B in a comparison."""

    key: str
    """Used in anchors: "a" or "b", or "run" for a single run."""
    name: str
    """"A" or "B", or "" for a single run."""
    config: str | None
    run: RunResult
    answers: AnswerEvalResult | None
    cards: dict[FailureType, list[Card]]
    errored: list[Card]

    @property
    def title(self) -> str:
        model = self.answers.answer_model.label if self.answers else "retrieval only"
        return f"{self.name}: {model}" if self.name else model


@dataclass(frozen=True)
class Table:
    header: list[str]
    rows: list[list[str]]
    row_classes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ChangedQuestion:
    question_id: str
    question: str
    outcomes: list[tuple[str, str]]
    """(status, anchor or "") per side."""


@dataclass(frozen=True)
class FailureCount:
    failure: FailureType
    meaning: str
    counts: list[tuple[int, str]]
    """(count, anchor of the first card or "") per side."""


@dataclass(frozen=True)
class Page:
    title: str
    subtitle: str
    source_name: str
    sides: list[Side]
    setup: Table
    warnings: list[str]
    summary: Table | None
    failure_counts: list[FailureCount]
    retrieval: list[tuple[str, Table]]
    """One reranking before/after table per distinct retrieval result, with a caption."""
    changed: list[ChangedQuestion]
    notes: list[str]


def load_results(path: Path) -> RunResult | Comparison:
    """A results file written by `eval` or `eval --compare`."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ReportError(f"Results file not found: {path}") from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReportError(f"{path} isn't a results file written by `rag eval`: {error}") from error
    try:
        if isinstance(raw, dict) and "configs" in raw:
            return Comparison.model_validate(raw)
        return RunResult.model_validate(raw)
    except ValidationError as error:
        raise ReportError(
            f"{path} isn't a results file written by `rag eval`, or was written by an "
            f"older version. First problem: {error.errors()[0]['msg']}"
        ) from error


def load_chunk_texts(index_dir: Path) -> ChunkTexts | None:
    """Every chunk's text from the index, or None if there's no readable index."""
    try:
        chunks = load_chunks(index_dir)
    except (OSError, ValueError):  # ValueError covers pydantic's ValidationError
        return None
    return {chunk.id: chunk.text for chunk in chunks} or None


def render_report(results: RunResult | Comparison, source_name: str) -> str:
    """The HTML page for a run or a comparison. Chunk text is read from each run's
    index directory (relative to the current directory), when there is one."""
    page = build_page(results, source_name)
    environment = Environment(
        loader=PackageLoader("rag_eval_lab"),
        autoescape=select_autoescape(default=True),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return environment.get_template("report.html.j2").render(page=page)


def build_page(results: RunResult | Comparison, source_name: str) -> Page:
    """Everything the template shows, worked out here so the template only lays it out."""
    named: list[tuple[str, str, str | None, RunResult]]
    if isinstance(results, Comparison):
        named = [
            ("a", "A", _display_path(results.configs[0]), results.runs[0]),
            ("b", "B", _display_path(results.configs[1]), results.runs[1]),
        ]
    else:
        named = [("run", "", None, results)]

    notes = []
    texts_by_dir: dict[str, ChunkTexts | None] = {}
    sides = []
    for key, name, config, run in named:
        index_dir = str(run.run.settings.get("paths", {}).get("index_dir", "index"))
        if index_dir not in texts_by_dir:
            texts_by_dir[index_dir] = load_chunk_texts(Path(index_dir))
            if texts_by_dir[index_dir] is None:
                notes.append(
                    "Chunk text isn't shown: no index was found where the run's settings "
                    "say it was, so only chunk ids are listed. Run `rag report` from the "
                    "project directory after `rag ingest`."
                )
        sides.append(_side(key, name, config, run, texts_by_dir[index_dir]))

    first = sides[0].run.run
    dataset = first.dataset
    commit = (first.git_commit or "unknown")[:7] + (
        " (uncommitted changes)" if first.git_dirty else ""
    )
    subtitle = (
        f"{dataset.name} v{dataset.version}, {dataset.questions} questions "
        f"({dataset.checked} labels checked by hand) · commit {commit} · "
        f"{first.timestamp.strftime('%Y-%m-%d %H:%M UTC')}"
    )
    if len(sides) == 2:
        title = " vs ".join(f"{side.name}: {side.config}" for side in sides)
    else:
        title = sides[0].title
    return Page(
        title=title,
        subtitle=subtitle,
        source_name=source_name,
        sides=sides,
        setup=_setup_table(sides),
        warnings=_warnings(sides),
        summary=_summary_table(sides),
        failure_counts=_failure_counts(sides),
        retrieval=_retrieval_tables(sides),
        changed=_changed(sides) if len(sides) == 2 else [],
        notes=notes,
    )


def _side(
    key: str, name: str, config: str | None, run: RunResult, texts: ChunkTexts | None
) -> Side:
    cards: dict[FailureType, list[Card]] = {failure: [] for failure in FAILURE_TYPES}
    errored = []
    if run.answers is not None:
        for outcome in run.answers.questions:
            if outcome.error is not None:
                errored.append(_card(key, outcome, run.answers.candidates, texts))
            elif outcome.classification and outcome.classification.failure:
                card = _card(key, outcome, run.answers.candidates, texts)
                cards[outcome.classification.failure].append(card)
    return Side(key, name, config, run, run.answers, cards, errored)


def _card(key: str, outcome: QuestionOutcome, candidates: int, texts: ChunkTexts | None) -> Card:
    answer = outcome.answer
    classification = outcome.classification
    given = {chunk.chunk_id: chunk.rank for chunk in outcome.retrieved}
    seen_hashes = {chunk.chunk_id: chunk.sha256 for chunk in answer.chunks} if answer else {}
    cited = {citation.chunk_id for citation in answer.citations} if answer else set()
    judgement = outcome.judgement

    expected = [
        ExpectedChunk(
            chunk_id=chunk_id,
            candidate_rank=outcome.candidate_ranks.get(chunk_id),
            given_rank=given.get(chunk_id),
            text=_text(texts, chunk_id),
        )
        for chunk_id in outcome.relevant
    ]
    retrieved = [
        RetrievedRow(
            rank=chunk.rank,
            chunk_id=chunk.chunk_id,
            score=chunk.score,
            first_stage_rank=chunk.retrieval_rank,
            expected=chunk.chunk_id in outcome.relevant,
            cited=chunk.chunk_id in cited,
            text=_text(texts, chunk.chunk_id),
            changed=_changed_since_run(texts, chunk.chunk_id, seen_hashes.get(chunk.chunk_id)),
        )
        for chunk in outcome.retrieved
    ]
    status = _status(outcome)
    if classification is not None:
        reason = classification.reason
        others = [str(p) for p in classification.problems if p != classification.failure]
    else:
        reason, others = outcome.error or "", []
    if outcome.judge_error:
        reason += f" The judge couldn't check the answer: {outcome.judge_error}"
    return Card(
        anchor=f"{key}-{outcome.question_id}",
        outcome=outcome,
        status=status,
        reason=reason,
        other_problems=others,
        expected=expected,
        retrieved=retrieved,
        answer_status=answer.status.replace("_", " ") if answer else None,
        answer=_segments(answer) if answer else [],
        claims=[Claim(c.claim, c.reason, c.supported) for c in judgement.claims]
        if judgement
        else [],
        judge_note=judgement.note if judgement else None,
    )


def _segments(answer: Answer) -> list[Segment]:
    """The answer text split into plain text and citations, each cited id marked
    valid or not, so the page can highlight citations of chunks never given."""
    valid = {citation.chunk_id: citation.valid for citation in answer.citations}
    segments = []
    position = 0
    for match in CITATION_PATTERN.finditer(answer.text):
        if match.start() > position:
            segments.append(Segment(answer.text[position : match.start()]))
        ids = [
            part.strip().removeprefix("c:").strip()
            for part in match.group(1).replace(";", ",").split(",")
        ]
        segments.append(
            Segment(
                match.group(0),
                [(chunk_id, valid.get(chunk_id, False)) for chunk_id in ids if chunk_id],
            )
        )
        position = match.end()
    if position < len(answer.text):
        segments.append(Segment(answer.text[position:]))
    return segments


def _text(texts: ChunkTexts | None, chunk_id: str) -> str | None:
    return texts.get(chunk_id) if texts is not None else None


def _changed_since_run(texts: ChunkTexts | None, chunk_id: str, seen_sha256: str | None) -> bool:
    text = _text(texts, chunk_id)
    if text is None or seen_sha256 is None:
        return False
    return hashlib.sha256(text.encode("utf-8")).hexdigest() != seen_sha256


def _setup_table(sides: list[Side]) -> Table:
    header = ["", *[side.name for side in sides]] if len(sides) > 1 else ["", ""]
    rows: list[list[str]] = []
    if any(side.config for side in sides):
        rows.append(["Config", *[side.config or "" for side in sides]])

    def describe(side: Side) -> list[str]:
        answers = side.answers
        if answers is None:
            return ["retrieval only"] * 5
        rerank = f"reranked by {answers.reranker}" if answers.reranker else "not reranked"
        gpu = [
            f"{role} {info.gpu.share:.0%}"
            for role, info in (("answers", answers.answer_model), ("judge", answers.judge))
            if info.gpu is not None
        ]
        return [
            answers.answer_model.label,
            f"{answers.mode}, top {answers.k} of {answers.candidates} candidates, {rerank}",
            answers.judge.label,
            sampling_description(answers),
            ", ".join(gpu) or "not recorded",
        ]

    described = [describe(side) for side in sides]
    labels = ["Answer model", "Retrieval", "Judge", "Sampling", "Share of model in GPU memory"]
    rows += [[label, *[d[i] for d in described]] for i, label in enumerate(labels)]
    return Table(header, rows)


def _warnings(sides: list[Side]) -> list[str]:
    answers = [side.answers for side in sides if side.answers is not None]
    warnings = []
    if any(a.judge_is_answer_model for a in answers):
        own = [s.name or "this run" for s in sides if s.answers and s.answers.judge_is_answer_model]
        warnings.append(
            f"The judge also wrote the answers for {' and '.join(own)}, so it may judge "
            "them too kindly."
        )
    if len({a.judge.label for a in answers}) > 1:
        warnings.append("The judges differ, so the faithfulness scores aren't directly comparable.")
    return warnings


def _summary_table(sides: list[Side]) -> Table | None:
    if any(side.answers is None for side in sides):
        return None
    summaries = [side.answers.summary for side in sides if side.answers is not None]
    rows = [*retrieval_rows([pipeline_mode(side.run) for side in sides]), *answer_rows(summaries)]
    if len(sides) == 2:
        return Table(
            ["metric", "A", "B", "B - A"],
            [
                [
                    row.name.strip(),
                    *[format_value(v, row.kind) for v in row.values],
                    difference(row.values[0], row.values[1], row.kind),
                ]
                for row in rows
            ],
            ["sub" if row.name.startswith("  ") else "" for row in rows],
        )
    return Table(
        ["metric", "value"],
        [[row.name.strip(), format_value(row.values[0], row.kind)] for row in rows],
        ["sub" if row.name.startswith("  ") else "" for row in rows],
    )


def _failure_counts(sides: list[Side]) -> list[FailureCount]:
    if all(side.answers is None for side in sides):
        return []
    return [
        FailureCount(
            failure,
            FAILURE_MEANINGS[failure],
            [
                (
                    len(side.cards[failure]),
                    side.cards[failure][0].anchor if side.cards[failure] else "",
                )
                for side in sides
            ],
        )
        for failure in FAILURE_TYPES
    ]


def _retrieval_tables(sides: list[Side]) -> list[tuple[str, Table]]:
    """Each retrieval mode with and without reranking: one table, or one per side
    when the two sides retrieved differently (not when only the model differs)."""
    measured = [side for side in sides if side.run.modes]
    if not measured:
        return []
    fingerprints = {_retrieval_fingerprint(side.run.modes) for side in measured}
    if len(fingerprints) == 1:
        caption = "Both runs retrieved the same way." if len(sides) == 2 else ""
        return [(caption, _retrieval_table(measured[0].run.modes))]
    return [(side.name, _retrieval_table(side.run.modes)) for side in measured]


def _retrieval_fingerprint(modes: list[ModeResult]) -> str:
    return json.dumps([[mode.label, mode.overall.model_dump(mode="json")] for mode in modes])


def _retrieval_table(modes: list[ModeResult]) -> Table:
    ks = sorted(modes[0].overall.recall_at)
    header = ["mode", *[f"recall@{k}" for k in ks], "MRR", "nDCG@10", "ms/query"]
    first_stage = {mode.mode: mode for mode in modes if mode.reranker is None}
    rows, classes = [], []
    for mode in modes:
        metrics = mode.overall
        rows.append(
            [
                mode.label,
                *[f"{metrics.recall_at[k]:.3f}" for k in ks],
                f"{metrics.mrr:.3f}",
                f"{metrics.ndcg_at_10:.3f}",
                f"{mode.mean_latency_ms:.1f}",
            ]
        )
        classes.append("")
        before = first_stage.get(mode.mode)
        if mode.reranker is not None and before is not None:
            rows.append(
                [
                    "change from reranking",
                    *[f"{metrics.recall_at[k] - before.overall.recall_at[k]:+.3f}" for k in ks],
                    f"{metrics.mrr - before.overall.mrr:+.3f}",
                    f"{metrics.ndcg_at_10 - before.overall.ndcg_at_10:+.3f}",
                    f"{mode.mean_latency_ms - before.mean_latency_ms:+.1f}",
                ]
            )
            classes.append("delta")
    return Table(header, rows, classes)


def _changed(sides: list[Side]) -> list[ChangedQuestion]:
    """Questions that ended differently on the two sides."""
    a, b = sides
    if a.answers is None or b.answers is None:
        return []
    changed = []
    for outcome_a, outcome_b in zip(a.answers.questions, b.answers.questions, strict=False):
        status_a, status_b = _status(outcome_a), _status(outcome_b)
        if status_a != status_b:
            changed.append(
                ChangedQuestion(
                    outcome_a.question_id,
                    outcome_a.question,
                    [
                        (status_a, "" if status_a == "passed" else f"a-{outcome_a.question_id}"),
                        (status_b, "" if status_b == "passed" else f"b-{outcome_b.question_id}"),
                    ],
                )
            )
    return changed


def _status(outcome: QuestionOutcome) -> str:
    if outcome.error is not None or outcome.classification is None:
        return "not answered"
    return outcome.classification.failure or "passed"


def _display_path(path: str) -> str:
    """A config path as given, but only its name if it's absolute, so the page
    doesn't reveal where the project lives on this machine."""
    return PurePath(path).name if PurePath(path).is_absolute() else PurePath(path).as_posix()
