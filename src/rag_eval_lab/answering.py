"""Answer a question from retrieved chunks, with checked citations (R6).

The model sees only the final chunks and must reply with JSON: a `status`
("answered" or "not_found") and an `answer` that cites chunks inline as
`[c:<chunk id>]` (R6.1). Saying "not found" is a field the model sets, not a
phrase to search for, so abstaining is unambiguous (R6.2). After generation,
every citation is checked against the chunks the model was actually given;
invalid ones are kept and flagged, never dropped (R6.3). See
docs/decisions/011-answer-format.md.
"""

import hashlib
import json
import re
from importlib import resources
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from rag_eval_lab import model_json
from rag_eval_lab.config import RetrievalMode
from rag_eval_lab.indexing import HEADING_SEPARATOR
from rag_eval_lab.providers.base import ChatModel, JsonSchema, ModelCall
from rag_eval_lab.retrieval import Hit, RetrievalResult

AnswerStatus = Literal["answered", "not_found"]

NOT_FOUND_TEXT = "Not found in the documents."
"""What `ask` shows when the documents don't contain the answer (R6.2)."""

ANSWER_SCHEMA: JsonSchema = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_found"]},
        "answer": {"type": "string"},
    },
    "required": ["status", "answer"],
    "additionalProperties": False,
}

CITATION_PATTERN = re.compile(r"\[c:([^\]]+)\]")
"""`[c:guide.md#12]`. A bracket listing several ids, `[c:a.md#1, c:b.md#2]`, is
split on commas and semicolons, since models sometimes write them that way."""


class AnswerError(Exception):
    """The model's reply wasn't the JSON the answer schema asks for."""


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    valid: bool
    """False if the answer cites a chunk the model was never given (R6.3)."""


class SourceChunk(BaseModel):
    """One chunk exactly as the model saw it (R6.4)."""

    model_config = ConfigDict(frozen=True)

    rank: int
    chunk_id: str
    sha256: str
    """Hash of the chunk's text, so a later change to the chunk shows up."""


class RetrievalInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: RetrievalMode
    k: int
    reranker: str | None


class Answer(BaseModel):
    """A generated answer and everything needed to check or reproduce it (R6.4)."""

    model_config = ConfigDict(frozen=True)

    question: str
    status: AnswerStatus
    text: str
    """The model's answer with inline citations, or, for "not_found", its note on
    what the documents don't cover."""
    citations: list[Citation]
    """Each distinct chunk id cited, in order of first appearance."""
    chunks: list[SourceChunk]
    retrieval: RetrievalInfo
    prompt_sha256: str
    """Hash of the system prompt, so answers from different prompt versions can be told apart."""
    call: ModelCall | None
    """None when no chunks were retrieved, so the model wasn't asked."""

    @property
    def invalid_citations(self) -> list[str]:
        return [citation.chunk_id for citation in self.citations if not citation.valid]

    @property
    def uncited(self) -> bool:
        """An answer that cites nothing can't be checked against the documents."""
        return self.status == "answered" and not self.citations


class _ModelReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AnswerStatus
    answer: str


def system_prompt() -> str:
    return (resources.files("rag_eval_lab") / "prompts" / "answer.md").read_text("utf-8")


def answer_question(question: str, retrieval: RetrievalResult, model: ChatModel) -> Answer:
    """Ask `model` to answer `question` from the retrieved chunks, then check its citations.

    Raises ProviderError if the call fails, or AnswerError if the reply isn't valid JSON.
    """
    system = system_prompt()
    chunks = [_source_chunk(hit) for hit in retrieval.hits]
    info = RetrievalInfo(mode=retrieval.mode, k=retrieval.k, reranker=retrieval.reranker)
    prompt_hash = _sha256(system)
    if not retrieval.hits:
        return Answer(
            question=question,
            status="not_found",
            text="No chunks were retrieved for this question.",
            citations=[],
            chunks=[],
            retrieval=info,
            prompt_sha256=prompt_hash,
            call=None,
        )

    response = model.complete(system, build_user_message(question, retrieval.hits), ANSWER_SCHEMA)
    reply = _parse_reply(response.text)
    provided = {chunk.chunk_id for chunk in chunks}
    return Answer(
        question=question,
        status=reply.status,
        text=reply.answer.strip(),
        citations=[
            Citation(chunk_id=chunk_id, valid=chunk_id in provided)
            for chunk_id in extract_citations(reply.answer)
        ],
        chunks=chunks,
        retrieval=info,
        prompt_sha256=prompt_hash,
        call=response.call,
    )


def build_user_message(question: str, hits: list[Hit]) -> str:
    """The chunks, each tagged with its id and heading path, then the question."""
    parts = []
    for hit in hits:
        heading = HEADING_SEPARATOR.join(hit.chunk.heading_path)
        parts.append(
            f'<chunk id="{hit.chunk.id}" heading="{heading}">\n{hit.chunk.text.strip()}\n</chunk>'
        )
    return "\n\n".join(parts) + f"\n\nQuestion: {question}"


def extract_citations(text: str) -> list[str]:
    """Distinct chunk ids cited in `text`, in order of first appearance."""
    cited: dict[str, None] = {}
    for match in CITATION_PATTERN.finditer(text):
        for part in re.split(r"[,;]", match.group(1)):
            chunk_id = part.strip().removeprefix("c:").strip()
            if chunk_id:
                cited[chunk_id] = None
    return list(cited)


def _parse_reply(text: str) -> _ModelReply:
    try:
        return _ModelReply.model_validate(model_json.loads(text))
    except (json.JSONDecodeError, ValidationError) as error:
        excerpt = text if len(text) <= 300 else text[:300] + "..."
        raise AnswerError(f"The model's reply wasn't the expected JSON: {excerpt!r}") from error


def _source_chunk(hit: Hit) -> SourceChunk:
    return SourceChunk(rank=hit.rank, chunk_id=hit.chunk.id, sha256=_sha256(hit.chunk.text))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
