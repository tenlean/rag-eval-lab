"""Tests for cited answer generation and citation checking (R6.1 to R6.4)."""

import hashlib
import json

import pytest
from fakes import FakeChatModel

from rag_eval_lab.answering import (
    ANSWER_SCHEMA,
    AnswerError,
    answer_question,
    build_user_message,
    extract_citations,
    system_prompt,
)
from rag_eval_lab.models import Chunk
from rag_eval_lab.retrieval import Hit, RetrievalResult


def make_hit(rank: int, chunk_id: str, text: str, heading: tuple[str, ...] = ()) -> Hit:
    source = chunk_id.split("#")[0]
    chunk = Chunk(
        id=chunk_id, source=source, index=rank, heading_path=heading,
        start=0, end=len(text), text=text,
    )  # fmt: skip
    return Hit(rank=rank, score=1.0 / rank, chunk=chunk)


HITS = [
    make_hit(
        1, "guides/install.md#3", "Run `uv self update` to upgrade uv.", ("Install", "Upgrading")
    ),
    make_hit(2, "reference/cli.md#40", "uv python install installs Python versions."),
]
RETRIEVAL = RetrievalResult(
    query="How do I upgrade uv?", mode="hybrid", k=2, hits=HITS, reranker="some/reranker"
)


def reply(status: str, answer: str) -> str:
    return json.dumps({"status": status, "answer": answer})


def test_model_sees_only_the_final_chunks_with_ids_and_the_question() -> None:
    """R6.1: the prompt holds exactly the retrieved chunks, each tagged with its id."""
    model = FakeChatModel(reply("answered", "Run `uv self update` [c:guides/install.md#3]."))

    answer_question("How do I upgrade uv?", RETRIEVAL, model)

    [(system, user, schema)] = model.requests
    assert system == system_prompt()
    assert schema == ANSWER_SCHEMA
    assert user == (
        '<chunk id="guides/install.md#3" heading="Install > Upgrading">\n'
        "Run `uv self update` to upgrade uv.\n</chunk>\n\n"
        '<chunk id="reference/cli.md#40" heading="">\n'
        "uv python install installs Python versions.\n</chunk>\n\n"
        "Question: How do I upgrade uv?"
    )


def test_system_prompt_requires_inline_citations_and_abstention() -> None:
    """R6.1, R6.2: the instructions name the citation format and the not_found status."""
    prompt = system_prompt()

    assert "[c:<id>]" in prompt
    assert '"not_found"' in prompt
    assert "Use only the information in these chunks" in prompt


def test_answer_with_valid_citations() -> None:
    """R6.1, R6.3: inline citations are extracted and checked against the given chunks."""
    text = (
        "Run `uv self update` [c:guides/install.md#3]. "
        "It also manages Python [c:reference/cli.md#40][c:guides/install.md#3]."
    )

    answer = answer_question("q", RETRIEVAL, FakeChatModel(reply("answered", text)))

    assert answer.status == "answered"
    assert answer.text == text
    assert [(c.chunk_id, c.valid) for c in answer.citations] == [
        ("guides/install.md#3", True),
        ("reference/cli.md#40", True),
    ]
    assert answer.invalid_citations == []
    assert not answer.uncited


def test_citation_of_a_chunk_never_given_is_flagged_not_dropped() -> None:
    """R6.3: a made-up or unretrieved chunk id stays in the answer, marked invalid."""
    text = "Upgrade with `uv self update` [c:guides/install.md#3][c:guides/upgrade.md#1]."

    answer = answer_question("q", RETRIEVAL, FakeChatModel(reply("answered", text)))

    assert answer.text == text
    assert [(c.chunk_id, c.valid) for c in answer.citations] == [
        ("guides/install.md#3", True),
        ("guides/upgrade.md#1", False),
    ]
    assert answer.invalid_citations == ["guides/upgrade.md#1"]


def test_answer_without_citations_is_flagged() -> None:
    answer = answer_question("q", RETRIEVAL, FakeChatModel(reply("answered", "Just upgrade.")))

    assert answer.citations == []
    assert answer.uncited


def test_not_found_is_an_explicit_status() -> None:
    """R6.2: abstention is the model's `not_found` status, not a guessed answer."""
    model = FakeChatModel(reply("not_found", "The documents don't cover Windows ARM builds."))

    answer = answer_question("Does uv support Windows ARM?", RETRIEVAL, model)

    assert answer.status == "not_found"
    assert answer.text == "The documents don't cover Windows ARM builds."
    assert not answer.uncited


def test_no_retrieved_chunks_abstains_without_calling_the_model() -> None:
    """R6.2: with nothing to answer from, there's nothing to ask the model."""
    model = FakeChatModel()
    empty = RetrievalResult(query="q", mode="bm25", k=5, hits=[])

    answer = answer_question("q", empty, model)

    assert answer.status == "not_found"
    assert answer.call is None
    assert model.requests == []


def test_answer_records_model_call_chunks_and_retrieval() -> None:
    """R6.4: provider, model, tokens, latency and the exact chunks seen are recorded."""
    answer = answer_question("q", RETRIEVAL, FakeChatModel(reply("answered", "x [c:a.md#1]")))

    assert answer.call is not None
    assert (answer.call.provider, answer.call.model) == ("ollama", "fake-chat-model")
    assert answer.call.input_tokens > 0
    assert answer.call.latency_ms == 12.5
    assert [(c.rank, c.chunk_id) for c in answer.chunks] == [
        (1, "guides/install.md#3"),
        (2, "reference/cli.md#40"),
    ]
    expected_hash = hashlib.sha256(b"Run `uv self update` to upgrade uv.").hexdigest()
    assert answer.chunks[0].sha256 == expected_hash
    assert (answer.retrieval.mode, answer.retrieval.k) == ("hybrid", 2)
    assert answer.retrieval.reranker == "some/reranker"
    assert answer.prompt_sha256 == hashlib.sha256(system_prompt().encode()).hexdigest()


@pytest.mark.parametrize(
    "text", ["not json", '{"status": "maybe", "answer": "x"}', '{"answer": "x"}']
)
def test_reply_that_breaks_the_schema_is_an_error(text: str) -> None:
    with pytest.raises(AnswerError, match="expected JSON"):
        answer_question("q", RETRIEVAL, FakeChatModel(text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A [c:a.md#1]. B [c:b.md#2].", ["a.md#1", "b.md#2"]),
        ("Repeated [c:a.md#1] and [c:a.md#1].", ["a.md#1"]),
        ("Two in one [c:a.md#1, c:b.md#2].", ["a.md#1", "b.md#2"]),
        ("Semicolons [c:a.md#1; b.md#2].", ["a.md#1", "b.md#2"]),
        ("Nested paths [c:guides/integration/docker.md#14].", ["guides/integration/docker.md#14"]),
        ("No citations, just [brackets] and [c:].", []),
    ],
)
def test_extract_citations(text: str, expected: list[str]) -> None:
    """R6.3: every citation form is found, in order, without duplicates."""
    assert extract_citations(text) == expected


def test_build_user_message_strips_surrounding_whitespace() -> None:
    message = build_user_message("q?", [make_hit(1, "a.md#0", "\n  text  \n")])

    assert message == '<chunk id="a.md#0" heading="">\ntext\n</chunk>\n\nQuestion: q?'


def test_reply_with_a_broken_unicode_escape_still_gives_an_encodable_answer() -> None:
    text = '{"status": "answered", "answer": "Use \\udcac uv [c:guides/install.md#3]."}'

    answer = answer_question("q", RETRIEVAL, FakeChatModel(text))

    assert answer.text == "Use � uv [c:guides/install.md#3]."
    answer.model_dump_json().encode("utf-8")
