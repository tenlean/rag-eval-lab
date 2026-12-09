"""Tests for the HTML failure report (R9.2), built from scripted runs."""

import re
from pathlib import Path

import pytest
from fakes import ScriptedChatModel
from markupsafe import escape
from test_answer_evaluation import (
    ANSWERS,
    RUN_INFO,
    VERDICTS,
    answered,
    evaluate,
    on,
    verdicts,
)

from rag_eval_lab.failures import FAILURE_MEANINGS
from rag_eval_lab.models import Chunk
from rag_eval_lab.report import ReportError, load_results, render_report
from rag_eval_lab.runs import Comparison, RunResult


@pytest.fixture(autouse=True)
def no_index_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, so the project's real index is never read."""
    monkeypatch.chdir(tmp_path)


def run(
    answers: dict[str, str | Exception] = ANSWERS, settings: dict[str, object] | None = None
) -> RunResult:
    info = RUN_INFO.model_copy(update={"settings": settings or {}})
    judge = ScriptedChatModel({**VERDICTS, "Question:": verdicts(True)}, model="judge-model")
    return RunResult(run=info, modes=[], answers=evaluate(answers, judge=judge))


def card(html: str, anchor: str) -> str:
    """The HTML of one failure card."""
    match = re.search(rf'<article class="card" id="{anchor}">.*?</article>', html, re.DOTALL)
    assert match, f"no card {anchor}"
    return match.group(0)


def test_every_failed_question_has_a_card_with_its_type_and_reason() -> None:
    """R9.2: for each failure, the question and why it was classified that way."""
    result = run()
    html = render_report(result, "run.json")

    assert result.answers is not None
    for outcome in result.answers.questions:
        failure = outcome.classification.failure if outcome.classification else None
        if failure is None and outcome.error is None:
            assert f'id="run-{outcome.question_id}"' not in html  # passed: no card
            continue
        text = card(html, f"run-{outcome.question_id}")
        assert outcome.question in text
        if failure:
            assert failure in text
            assert outcome.classification is not None
            assert escape(outcome.classification.reason) in text


def test_card_shows_expected_and_retrieved_chunks_the_answer_and_the_judge() -> None:
    """R9.2: expected chunks, retrieved chunks with ranks and scores, the answer."""
    html = render_report(run(), "run.json")

    ranking_miss = card(html, "run-q2")
    assert '<span class="id">c</span>' in ranking_miss  # expected
    assert "#4" in ranking_miss  # its rank among the candidates
    assert "1.000" in ranking_miss  # score of the top retrieved chunk (1 / rank)

    invalid = card(html, "run-q6")
    assert '<span class="cite invalid" title="never given to the model">[c:zz]</span>' in invalid
    assert '<span class="cite" title="given to the model">[c:a]</span>' in invalid

    unsupported = card(html, "run-q7")
    assert '<li class="no">' in unsupported
    assert '<li class="yes">' in unsupported


def test_summary_and_count_per_failure_type() -> None:
    """R9.2: a summary table and a count per failure type, linked to the first card."""
    html = render_report(run(), "run.json")

    assert "<td>faithfulness</td>" in html
    for meaning in FAILURE_MEANINGS.values():
        assert escape(meaning) in html
    assert '<a href="#run-q2">1</a>' in html
    assert "Not answered (1)" in html  # q8's reply broke the schema


def test_model_output_is_escaped() -> None:
    """Answers and judge reasons are model output: they must not become page markup."""
    html = render_report(
        run({**ANSWERS, on("q6"): answered("<script>alert(1)</script> [c:zz]")}), "r.json"
    )

    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_page_is_self_contained() -> None:
    """The page loads nothing from elsewhere, so it opens offline and can be published."""
    html = render_report(run(), "run.json")

    assert not re.search(r"""(src|href)=["']?(https?:)?//""", html)
    assert "<script" not in html
    assert "<link" not in html


def test_chunk_text_comes_from_the_index_and_changes_are_marked(tmp_path: Path) -> None:
    index = tmp_path / "my-index"
    index.mkdir()
    chunks = [
        Chunk(id="a", source="s", index=0, heading_path=(), start=0, end=1, text="text a"),
        Chunk(id="x", source="s", index=1, heading_path=(), start=0, end=1, text="edited since"),
    ]
    (index / "chunks.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in chunks))

    html = render_report(run(settings={"paths": {"index_dir": "my-index"}}), "run.json")

    q6 = card(html, "run-q6")
    assert "<pre>text a</pre>" in q6
    assert "<pre>edited since</pre>" in q6
    assert q6.count("changed since the run") == 1  # x's text was "text x" when answered
    assert escape("Chunk text isn't shown") not in html


def test_without_an_index_the_page_says_why_chunk_text_is_missing() -> None:
    html = render_report(run(), "run.json")

    assert escape("Chunk text isn't shown") in html
    assert "<pre>" not in html


def test_comparison_shows_both_sides_and_the_questions_that_changed() -> None:
    """R9.2 for `eval --compare` files: B answers q5 instead of abstaining."""
    a = run()
    b = run({**ANSWERS, on("q5"): answered("A [c:a].")})
    comparison = Comparison(
        configs=["rag.toml", "/home/someone/project/configs/b.toml"], runs=[a, b]
    )

    html = render_report(comparison, "compare.json")

    assert "A: rag.toml vs B: b.toml" in html
    assert "/home/someone" not in html  # an absolute config path shows only its name
    assert 'id="a-q5"' in html and 'id="b-q5"' not in html
    changed = html[html.index('id="changed"') :]
    assert '<a href="#a-q5"><span class="tag fail">false_abstain</span></a>' in changed
    assert '<span class="tag ok">passed</span>' in changed
    assert '<th class="num">B - A</th>' in html


def test_page_never_shows_machine_details() -> None:
    """The report can be published: no devices and no paths outside the project."""
    result = run(settings={"paths": {"index_dir": "/home/someone/index"}})
    info = result.run.model_copy(update={"devices": {"embedding": "cuda (Some GPU 9000)"}})

    html = render_report(result.model_copy(update={"run": info}), "run.json")

    assert "Some GPU" not in html
    assert "/home/someone" not in html


def test_retrieval_only_run_explains_there_are_no_answers() -> None:
    html = render_report(RunResult(run=RUN_INFO, modes=[], answers=None), "run.json")

    assert "This run measured retrieval only" in html


def test_load_results_reads_runs_and_comparisons(tmp_path: Path) -> None:
    single = tmp_path / "run.json"
    single.write_text(run().model_dump_json())
    compare = tmp_path / "compare.json"
    compare.write_text(Comparison(configs=["a", "b"], runs=[run(), run()]).model_dump_json())

    assert isinstance(load_results(single), RunResult)
    assert isinstance(load_results(compare), Comparison)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "not found"),
        ("not json", "isn't a results file"),
        ('{"x": 1}', "isn't a results file"),
    ],
)
def test_load_results_rejects_other_files_clearly(
    tmp_path: Path, content: str | None, message: str
) -> None:
    path = tmp_path / "results.json"
    if content is not None:
        path.write_text(content)

    with pytest.raises(ReportError, match=message):
        load_results(path)


def test_answer_text_keeps_every_character() -> None:
    """Splitting an answer into text and citations keeps all its text; a citation of
    several chunks is shown as one tag per chunk."""
    result = run({**ANSWERS, on("q7"): answered("Start [c:a, c:x] middle [c:a]; end.")})

    q7 = card(render_report(result, "r.json"), "run-q7")
    shown = re.sub(r"<[^>]+>", "", q7[q7.index('<div class="answer">') :].split("</div>")[0])

    assert shown == "Start [c:a][c:x] middle [c:a]; end."
