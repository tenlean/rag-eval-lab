"""Tests for the faithfulness judge (R8.2, R11.4)."""

import json

import pytest
from fakes import FakeChatModel

from rag_eval_lab.answering import Answer, Citation, RetrievalInfo, SourceChunk
from rag_eval_lab.judging import (
    JUDGE_SCHEMA,
    NOTHING_CITED,
    JudgeError,
    build_judge_message,
    judge_answer,
    judge_prompt,
)

CHUNKS = {
    "guides/install.md#3": "Run `uv self update` to upgrade uv.",
    "reference/cli.md#40": "uv python install installs Python versions.",
}


def make_answer(text: str, citations: list[tuple[str, bool]]) -> Answer:
    return Answer(
        question="How do I upgrade uv?",
        status="answered",
        text=text,
        citations=[Citation(chunk_id=chunk_id, valid=valid) for chunk_id, valid in citations],
        chunks=[
            SourceChunk(rank=rank, chunk_id=chunk_id, sha256="x")
            for rank, chunk_id in enumerate(CHUNKS, start=1)
        ],
        retrieval=RetrievalInfo(mode="hybrid", k=2, reranker=None),
        prompt_sha256="p",
        call=None,
    )


def verdicts(*supported: bool) -> str:
    return json.dumps(
        {
            "claims": [
                {"claim": f"claim {i}", "reason": "because", "supported": value}
                for i, value in enumerate(supported, start=1)
            ]
        }
    )


def test_judge_sees_only_the_validly_cited_chunks_the_question_and_the_answer() -> None:
    """R8.2: claims are checked against the chunks the answer cites, not all it was given."""
    answer = make_answer(
        "Run `uv self update` [c:guides/install.md#3][c:made/up.md#1].",
        [("guides/install.md#3", True), ("made/up.md#1", False)],
    )
    judge = FakeChatModel(verdicts(True))

    judge_answer(answer, CHUNKS, judge)

    [(system, user, schema)] = judge.requests
    assert system == judge_prompt()
    assert schema == JUDGE_SCHEMA
    assert user == (
        '<chunk id="guides/install.md#3">\nRun `uv self update` to upgrade uv.\n</chunk>\n\n'
        "Question: How do I upgrade uv?\n\n"
        "Answer: Run `uv self update` [c:guides/install.md#3][c:made/up.md#1]."
    )


def test_faithfulness_is_the_share_of_supported_claims() -> None:
    """R8.2: 3 of 4 claims supported -> 0.75, and the unsupported one is kept with its reason."""
    answer = make_answer("x [c:guides/install.md#3]", [("guides/install.md#3", True)])

    judgement = judge_answer(answer, CHUNKS, FakeChatModel(verdicts(True, False, True, True)))

    assert judgement.faithfulness == 0.75
    assert [v.claim for v in judgement.unsupported] == ["claim 2"]
    assert judgement.call is not None
    assert judgement.call.model == "fake-chat-model"


def test_answer_citing_no_given_chunk_is_unsupported_without_asking_the_judge() -> None:
    """With nothing validly cited, nothing supports the answer: faithfulness 0."""
    judge = FakeChatModel()

    for citations in ([], [("made/up.md#1", False)]):
        judgement = judge_answer(make_answer("Just upgrade.", citations), CHUNKS, judge)

        assert judgement.faithfulness == 0.0
        assert judgement.note == NOTHING_CITED
        assert judgement.call is None
    assert judge.requests == []


def test_no_claims_found_leaves_faithfulness_undefined() -> None:
    answer = make_answer("x [c:guides/install.md#3]", [("guides/install.md#3", True)])

    judgement = judge_answer(answer, CHUNKS, FakeChatModel(verdicts()))

    assert judgement.faithfulness is None
    assert judgement.note == "The judge found no claims to check."


@pytest.mark.parametrize(
    "reply", ["not json", '{"claims": [{"claim": "c"}]}', '{"verdict": "fine"}']
)
def test_reply_that_breaks_the_schema_is_an_error(reply: str) -> None:
    answer = make_answer("x [c:guides/install.md#3]", [("guides/install.md#3", True)])

    with pytest.raises(JudgeError, match="expected JSON"):
        judge_answer(answer, CHUNKS, FakeChatModel(reply))


def test_judge_prompt_asks_for_reason_before_verdict_and_chunks_only() -> None:
    """R8.2: the judge prompt lives in the repo and pins down what "supported" means."""
    prompt = judge_prompt()

    assert "Judge only against the chunks, never against your own knowledge" in prompt
    assert "Write this before deciding" in prompt
    assert list(JUDGE_SCHEMA["properties"]["claims"]["items"]["properties"]) == [
        "claim",
        "reason",
        "supported",
    ]


def test_build_judge_message_lists_each_cited_chunk() -> None:
    answer = make_answer("a [c:x.md#1] b [c:y.md#2]", [("x.md#1", True), ("y.md#2", True)])

    message = build_judge_message(answer, {"x.md#1": " one ", "y.md#2": "two"})

    assert message.startswith(
        '<chunk id="x.md#1">\none\n</chunk>\n\n<chunk id="y.md#2">\ntwo\n</chunk>\n\n'
    )
