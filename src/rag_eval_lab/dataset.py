"""The labelled evaluation set: questions, the chunks that answer them, reference answers.

A dataset is two files side by side (R7.5):

- `<name>.jsonl`: one question per line, in a fixed order.
- `<name>.meta.json`: which corpus version and chunk settings the labels refer to.

Each label stores the chunk's ID *and* a SHA-256 of its text. Chunk IDs are
positions, so if the corpus or the chunking changed, an ID could silently point
at different text; the hash turns that into a clear error instead of quietly
wrong metrics. See docs/decisions/007-eval-set-format.md.
"""

import hashlib
from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_eval_lab.config import ChunkingSettings
from rag_eval_lab.files import write_atomically
from rag_eval_lab.models import Chunk

QuestionType = Literal["factual", "keyword", "paraphrase", "multi_chunk", "unanswerable"]
"""What kind of retrieval challenge a question is, so results can be broken down:

- factual: a direct question about one passage, in the docs' own words.
- keyword: hinges on an exact term (a flag, variable, file name).
- paraphrase: asks in different words than the docs use.
- multi_chunk: the answer is spread over more than one chunk.
- unanswerable: the docs don't contain the answer (R7.3).
"""


class DatasetError(Exception):
    """Raised when a dataset can't be loaded or doesn't match the index."""


class ChunkLabel(BaseModel):
    """A chunk that contains (part of) the answer, pinned to its exact text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    text_sha256: str


class EvalQuestion(BaseModel):
    """One labelled question (R7.2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    type: QuestionType
    relevant_chunks: list[ChunkLabel]
    reference_answer: str = Field(min_length=1)
    checked: bool = False
    """True once a person has checked this question's labels by hand (R7.4)."""

    @model_validator(mode="after")
    def labels_match_type(self) -> Self:
        if self.type == "unanswerable" and self.relevant_chunks:
            raise ValueError(f"{self.id}: an unanswerable question can't have relevant chunks")
        if self.type != "unanswerable" and not self.relevant_chunks:
            raise ValueError(f"{self.id}: an answerable question needs at least one chunk")
        return self

    @property
    def answerable(self) -> bool:
        return bool(self.relevant_chunks)

    @property
    def relevant_ids(self) -> set[str]:
        return {label.chunk_id for label in self.relevant_chunks}


class DatasetMeta(BaseModel):
    """What the labels were made against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    version: int = Field(ge=1)
    corpus: str
    """Human-readable corpus and version, e.g. "uv documentation, tag 0.13.13"."""
    corpus_dir: str
    """Where the corpus lives, relative to the repository root."""
    chunking: ChunkingSettings
    """The chunk settings the chunk IDs were made with."""


class EvalDataset(BaseModel):
    model_config = ConfigDict(frozen=True)

    meta: DatasetMeta
    questions: list[EvalQuestion]

    @model_validator(mode="after")
    def ids_are_unique(self) -> Self:
        duplicates = [qid for qid, n in Counter(q.id for q in self.questions).items() if n > 1]
        if duplicates:
            raise ValueError(f"Duplicate question IDs: {', '.join(sorted(duplicates))}")
        return self

    @property
    def checked_count(self) -> int:
        return sum(question.checked for question in self.questions)


def meta_path_for(questions_path: Path) -> Path:
    """`uv-docs-v1.jsonl` → `uv-docs-v1.meta.json`."""
    return questions_path.with_suffix(".meta.json")


def load_dataset(questions_path: Path) -> EvalDataset:
    meta_path = meta_path_for(questions_path)
    if not questions_path.is_file() or not meta_path.is_file():
        raise DatasetError(f"Dataset needs both {questions_path} and {meta_path}")
    try:
        meta = DatasetMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        questions = [
            EvalQuestion.model_validate_json(line)
            for line in questions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return EvalDataset(meta=meta, questions=questions)
    except ValidationError as error:
        raise DatasetError(f"Invalid dataset {questions_path}:\n{error}") from error


def save_questions(questions_path: Path, questions: list[EvalQuestion]) -> None:
    """Write the questions, one per line, keeping their order. Atomic, so a crash mid-review
    can't lose labels."""
    write_atomically(
        questions_path, "".join(question.model_dump_json() + "\n" for question in questions)
    )


def chunk_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_for(chunk: Chunk) -> ChunkLabel:
    """Pin a chunk as a label: its ID plus a hash of its current text."""
    return ChunkLabel(chunk_id=chunk.id, text_sha256=chunk_text_hash(chunk.text))


def check_against_index(
    dataset: EvalDataset, chunks: list[Chunk], chunking: ChunkingSettings
) -> None:
    """Refuse to evaluate if any label no longer points at the text it was made for."""
    if chunking != dataset.meta.chunking:
        raise DatasetError(
            f"The dataset was labelled with chunk settings {dataset.meta.chunking}, but "
            f"rag.toml has {chunking}. Use the dataset's settings and re-run `rag ingest`."
        )
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    problems: list[str] = []
    for question in dataset.questions:
        for label in question.relevant_chunks:
            chunk = chunks_by_id.get(label.chunk_id)
            if chunk is None:
                problems.append(f"{question.id}: chunk {label.chunk_id} is not in the index")
            elif chunk_text_hash(chunk.text) != label.text_sha256:
                problems.append(f"{question.id}: chunk {label.chunk_id} has different text")
    if problems:
        raise DatasetError(
            f"The index doesn't match the dataset's labels (was it built from "
            f"{dataset.meta.corpus_dir}?):\n  " + "\n  ".join(problems)
        )
