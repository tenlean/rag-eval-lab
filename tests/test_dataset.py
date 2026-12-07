"""Tests for the evaluation dataset format and its checks (R7.2, R7.3, R7.5)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval_lab.config import ChunkingSettings
from rag_eval_lab.dataset import (
    DatasetError,
    DatasetMeta,
    EvalDataset,
    EvalQuestion,
    check_against_index,
    label_for,
    load_dataset,
    meta_path_for,
    save_questions,
)
from rag_eval_lab.models import Chunk

SETTINGS = ChunkingSettings(chunk_size=1000, chunk_overlap=150)


def make_chunk(chunk_id: str, text: str) -> Chunk:
    source, index = chunk_id.split("#")
    return Chunk(
        id=chunk_id, source=source, index=int(index), heading_path=(), start=0,
        end=len(text), text=text,
    )  # fmt: skip


CHUNK = make_chunk("cache.md#0", "uv cache clean removes the cache.")
META = DatasetMeta(
    name="test", version=1, corpus="test corpus", corpus_dir="data/test", chunking=SETTINGS
)


def answerable(qid: str = "q1") -> EvalQuestion:
    return EvalQuestion(
        id=qid, question="How do I clear the cache?", type="keyword",
        relevant_chunks=[label_for(CHUNK)], reference_answer="Run uv cache clean.",
    )  # fmt: skip


def unanswerable(qid: str = "q2") -> EvalQuestion:
    return EvalQuestion(
        id=qid, question="Does uv support Fortran?", type="unanswerable",
        relevant_chunks=[], reference_answer="Not found in the documents.",
    )  # fmt: skip


def write_dataset(tmp_path: Path, questions: list[EvalQuestion]) -> Path:
    path = tmp_path / "test-v1.jsonl"
    save_questions(path, questions)
    meta_path_for(path).write_text(META.model_dump_json())
    return path


def test_round_trip_keeps_order_and_fields(tmp_path: Path) -> None:
    """R7.5: questions are stored as JSONL, one per line, in order."""
    path = write_dataset(tmp_path, [answerable("q1"), unanswerable("q2")])

    dataset = load_dataset(path)

    assert [q.id for q in dataset.questions] == ["q1", "q2"]
    assert dataset.questions[0] == answerable("q1")
    assert len(path.read_text().splitlines()) == 2
    assert dataset.meta == META


def test_questions_start_unchecked() -> None:
    """R7.4: only a person marks a label as checked."""
    assert answerable().checked is False
    assert EvalDataset(meta=META, questions=[answerable()]).checked_count == 0


def test_unanswerable_question_cannot_have_chunks() -> None:
    """R7.3: an unanswerable question is defined by having no relevant chunks."""
    with pytest.raises(ValidationError, match="can't have relevant chunks"):
        EvalQuestion(
            id="q", question="?", type="unanswerable",
            relevant_chunks=[label_for(CHUNK)], reference_answer="-",
        )  # fmt: skip


def test_answerable_question_needs_a_chunk() -> None:
    """R7.2: every answerable question is labelled with at least one chunk."""
    with pytest.raises(ValidationError, match="needs at least one chunk"):
        EvalQuestion(id="q", question="?", type="factual", relevant_chunks=[], reference_answer="-")


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Duplicate question IDs: q1"):
        EvalDataset(meta=META, questions=[answerable("q1"), answerable("q1")])


def test_labels_matching_the_index_pass() -> None:
    check_against_index(EvalDataset(meta=META, questions=[answerable()]), [CHUNK], SETTINGS)


def test_label_pointing_at_changed_text_is_refused() -> None:
    """R7.5: a chunk ID whose text changed would silently skew metrics, so it's an error."""
    changed = make_chunk("cache.md#0", "Different text now.")

    with pytest.raises(DatasetError, match=r"cache\.md#0 has different text"):
        check_against_index(EvalDataset(meta=META, questions=[answerable()]), [changed], SETTINGS)


def test_label_for_a_missing_chunk_is_refused() -> None:
    with pytest.raises(DatasetError, match="not in the index"):
        check_against_index(EvalDataset(meta=META, questions=[answerable()]), [], SETTINGS)


def test_different_chunk_settings_are_refused() -> None:
    other = ChunkingSettings(chunk_size=500, chunk_overlap=50)

    with pytest.raises(DatasetError, match="labelled with chunk settings"):
        check_against_index(EvalDataset(meta=META, questions=[answerable()]), [CHUNK], other)


def test_missing_meta_file_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    save_questions(path, [answerable()])

    with pytest.raises(DatasetError, match="needs both"):
        load_dataset(path)


def test_malformed_line_is_a_clear_error(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [answerable()])
    path.write_text('{"id": "q1"}\n')

    with pytest.raises(DatasetError, match="Invalid dataset"):
        load_dataset(path)
