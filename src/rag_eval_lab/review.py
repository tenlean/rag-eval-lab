"""Check evaluation labels by hand, one question at a time (R7.4).

For each question that hasn't been checked yet, the reviewer sees the question,
its reference answer, the full text of every labelled chunk, and the top
retrieved chunks that are *not* labelled, which is where a missing label would
show up. They can accept, edit the chunk IDs, edit the reference answer, skip,
or quit.

The dataset file is saved after every change, and each session starts at the
first unchecked question, so a review can be spread over several sessions.
"""

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ValidationError

from rag_eval_lab.dataset import EvalQuestion, label_for, load_dataset, save_questions
from rag_eval_lab.indexing import HEADING_SEPARATOR
from rag_eval_lab.models import Chunk

Prompt = Callable[[str], str]
Echo = Callable[[str], None]
Search = Callable[[str], list[Chunk]]
"""Returns the top chunks for a question, best first."""

CHOICES = "[a]ccept  [e]dit chunks  [r]eference answer  [s]kip  [q]uit"


class ReviewSummary(BaseModel):
    accepted: int = 0
    skipped: int = 0
    checked: int = 0
    """Checked questions in the whole dataset after this session."""
    total: int = 0


def review_dataset(
    questions_path: Path,
    chunks_by_id: dict[str, Chunk],
    search: Search,
    prompt: Prompt,
    echo: Echo,
    unlabelled_to_show: int,
) -> ReviewSummary:
    """Walk through every unchecked question, saving after each change."""
    questions = list(load_dataset(questions_path).questions)
    summary = ReviewSummary(total=len(questions))
    for position, question in enumerate(questions):
        if question.checked:
            continue
        checked_so_far = sum(q.checked for q in questions)
        while True:
            _show(question, position, questions, checked_so_far, chunks_by_id, search, echo,
                  unlabelled_to_show)  # fmt: skip
            choice = prompt(CHOICES).strip().lower()
            if choice == "a":
                question = question.model_copy(update={"checked": True})
                summary.accepted += 1
            elif choice == "e":
                question = _edit_chunks(question, chunks_by_id, prompt, echo)
            elif choice == "r":
                question = _edit_reference(question, prompt)
            elif choice == "s":
                summary.skipped += 1
            elif choice == "q":
                summary.checked = sum(q.checked for q in questions)
                return summary
            else:
                echo(f"Please choose one of: {CHOICES}")
                continue
            questions[position] = question
            save_questions(questions_path, questions)
            if choice in ("a", "s"):
                break
    summary.checked = sum(q.checked for q in questions)
    return summary


def _show(
    question: EvalQuestion,
    position: int,
    questions: list[EvalQuestion],
    checked: int,
    chunks_by_id: dict[str, Chunk],
    search: Search,
    echo: Echo,
    unlabelled_to_show: int,
) -> None:
    echo("")
    echo("=" * 78)
    echo(
        f"{question.id}  ({position + 1} of {len(questions)}, {checked} checked)  "
        f"type: {question.type}"
    )
    echo(f"Q: {question.question}")
    echo(f"Reference answer: {question.reference_answer}")
    if question.answerable:
        echo("")
        echo("Labelled chunks (each should contain the answer, or part of it):")
        for label in question.relevant_chunks:
            _show_chunk(chunks_by_id[label.chunk_id], echo, full=True)
        heading = "Top results that are NOT labelled (does any of them also answer it?):"
    else:
        heading = "Top results (none of them should contain the answer):"
    echo("")
    echo(heading)
    others = [c for c in search(question.question) if c.id not in question.relevant_ids]
    for chunk in others[:unlabelled_to_show]:
        _show_chunk(chunk, echo, full=False)


def _show_chunk(chunk: Chunk, echo: Echo, full: bool) -> None:
    echo(f"  [{chunk.id}] {HEADING_SEPARATOR.join(chunk.heading_path)}")
    text = chunk.text if full else chunk.text[:300] + ("..." if len(chunk.text) > 300 else "")
    for line in text.splitlines():
        echo(f"    | {line}")


def _edit_chunks(
    question: EvalQuestion, chunks_by_id: dict[str, Chunk], prompt: Prompt, echo: Echo
) -> EvalQuestion:
    """Replace the labels. An empty list makes the question unanswerable, and vice versa."""
    raw = prompt("Chunk IDs, comma-separated (empty = unanswerable)")
    chunk_ids = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [chunk_id for chunk_id in chunk_ids if chunk_id not in chunks_by_id]
    if unknown:
        echo(f"Unknown chunk IDs, nothing changed: {', '.join(unknown)}")
        return question
    question_type = question.type
    if not chunk_ids:
        question_type = "unanswerable"
    elif question.type == "unanswerable":
        question_type = "factual"
        echo("Now answerable; its type is set to 'factual'. Edit the file to refine it.")
    try:
        return EvalQuestion.model_validate(
            question.model_dump()
            | {
                "type": question_type,
                "relevant_chunks": [label_for(chunks_by_id[c]) for c in chunk_ids],
            }
        )
    except ValidationError as error:
        echo(f"Not changed: {error}")
        return question


def _edit_reference(question: EvalQuestion, prompt: Prompt) -> EvalQuestion:
    answer = prompt("New reference answer").strip()
    return question.model_copy(update={"reference_answer": answer}) if answer else question
