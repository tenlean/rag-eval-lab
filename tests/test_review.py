"""Tests for checking evaluation labels by hand (R7.4)."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_eval_lab.config import ChunkingSettings
from rag_eval_lab.dataset import (
    DatasetMeta,
    EvalQuestion,
    label_for,
    load_dataset,
    meta_path_for,
    save_questions,
)
from rag_eval_lab.models import Chunk
from rag_eval_lab.review import ReviewSummary, review_dataset


def make_chunk(chunk_id: str, text: str) -> Chunk:
    source, index = chunk_id.split("#")
    return Chunk(
        id=chunk_id, source=source, index=int(index), heading_path=("Cache",),
        start=0, end=len(text), text=text,
    )  # fmt: skip


CHUNKS = {
    c.id: c
    for c in [
        make_chunk("cache.md#0", "Run uv cache clean to remove all cache entries."),
        make_chunk("cache.md#1", "uv cache prune removes unused entries."),
        make_chunk("python.md#0", "uv python install downloads Python."),
    ]
}


def question(qid: str, chunk_ids: list[str]) -> EvalQuestion:
    return EvalQuestion(
        id=qid,
        question=f"Question {qid}?",
        type="factual" if chunk_ids else "unanswerable",
        relevant_chunks=[label_for(CHUNKS[c]) for c in chunk_ids],
        reference_answer=f"Answer {qid}.",
    )


@pytest.fixture
def questions_path(tmp_path: Path) -> Path:
    path = tmp_path / "set-v1.jsonl"
    save_questions(
        path, [question("q1", ["cache.md#0"]), question("q2", []), question("q3", ["python.md#0"])]
    )
    meta = DatasetMeta(
        name="set", version=1, corpus="test", corpus_dir="x", chunking=ChunkingSettings()
    )
    meta_path_for(path).write_text(meta.model_dump_json())
    return path


class Session:
    """Feeds scripted answers to the review and records everything it prints."""

    def __init__(self, answers: list[str]) -> None:
        self._answers: Iterator[str] = iter(answers)
        self.output: list[str] = []

    def prompt(self, text: str) -> str:
        return next(self._answers)

    def echo(self, text: str) -> None:
        self.output.append(text)

    @property
    def text(self) -> str:
        return "\n".join(self.output)

    def run(self, path: Path) -> ReviewSummary:
        return review_dataset(
            path, CHUNKS, lambda q: list(CHUNKS.values()), self.prompt, self.echo, 5
        )


def checked_ids(path: Path) -> list[str]:
    return [q.id for q in load_dataset(path).questions if q.checked]


def test_accepting_saves_before_the_next_question(questions_path: Path) -> None:
    """R7.4: each answer is on disk before the next question is asked."""
    on_disk_when_asked: list[list[str]] = []
    answers = iter(["a", "q"])

    def prompt(text: str) -> str:
        on_disk_when_asked.append(checked_ids(questions_path))
        return next(answers)

    review_dataset(questions_path, CHUNKS, lambda q: [], prompt, lambda text: None, 5)

    assert on_disk_when_asked == [[], ["q1"]]


def test_review_resumes_at_the_first_unchecked_question(questions_path: Path) -> None:
    """Reviews can be spread over several sessions."""
    Session(["a", "q"]).run(questions_path)

    second = Session(["q"])
    second.run(questions_path)

    assert checked_ids(questions_path) == ["q1"]
    assert "q2  (2 of 3, 1 checked)" in second.text
    assert "q1  (" not in second.text


def test_skipped_questions_stay_unchecked_and_come_back(questions_path: Path) -> None:
    summary = Session(["s", "a", "a"]).run(questions_path)

    assert summary == ReviewSummary(accepted=2, skipped=1, checked=2, total=3)
    assert checked_ids(questions_path) == ["q2", "q3"]
    next_session = Session(["q"])
    next_session.run(questions_path)
    assert "q1  (1 of 3, 2 checked)" in next_session.text


def test_labelled_chunks_are_shown_in_full_and_others_separately(questions_path: Path) -> None:
    session = Session(["q"])
    session.run(questions_path)

    labelled, _, others = session.text.partition("Top results that are NOT labelled")
    assert "[cache.md#0]" in labelled
    assert "| Run uv cache clean to remove all cache entries." in labelled
    assert "[cache.md#0]" not in others
    assert "[cache.md#1]" in others


def test_unanswerable_question_asks_that_no_result_answers_it(questions_path: Path) -> None:
    session = Session(["a", "q"])
    session.run(questions_path)

    assert "none of them should contain the answer" in session.text


def test_editing_chunks_relabels_with_hashes_then_shows_it_again(questions_path: Path) -> None:
    Session(["e", "cache.md#0, cache.md#1", "a", "q"]).run(questions_path)

    first = load_dataset(questions_path).questions[0]
    assert first.relevant_ids == {"cache.md#0", "cache.md#1"}
    assert first.relevant_chunks[1] == label_for(CHUNKS["cache.md#1"])
    assert first.checked


def test_clearing_chunks_makes_the_question_unanswerable(questions_path: Path) -> None:
    Session(["e", "", "a", "q"]).run(questions_path)

    first = load_dataset(questions_path).questions[0]
    assert first.type == "unanswerable"
    assert first.relevant_chunks == []


def test_unknown_chunk_ids_change_nothing(questions_path: Path) -> None:
    session = Session(["e", "nope.md#9", "q"])
    session.run(questions_path)

    assert "Unknown chunk IDs, nothing changed: nope.md#9" in session.text
    assert load_dataset(questions_path).questions[0].relevant_ids == {"cache.md#0"}


def test_reference_answer_can_be_edited(questions_path: Path) -> None:
    Session(["r", "Use `uv cache clean`.", "a", "q"]).run(questions_path)

    assert load_dataset(questions_path).questions[0].reference_answer == "Use `uv cache clean`."


def test_unknown_choice_asks_again(questions_path: Path) -> None:
    session = Session(["x", "q"])
    session.run(questions_path)

    assert "Please choose one of" in session.text
    assert checked_ids(questions_path) == []
