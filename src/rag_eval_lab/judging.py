"""Check whether an answer's claims are supported by the chunks it cites (R8.2).

A second model, the judge, reads the chunks an answer validly cites and the
answer, splits the answer into claims and decides for each one whether the
chunks support it. Faithfulness is the share of claims supported. The judge's
provider and model are configured apart from the answer model (R11.4), and its
prompt is `src/rag_eval_lab/prompts/judge.md`. See
docs/decisions/013-faithfulness-judge.md.
"""

import hashlib
import json
from importlib import resources

from pydantic import BaseModel, ConfigDict, ValidationError

from rag_eval_lab import model_json
from rag_eval_lab.answering import Answer
from rag_eval_lab.providers.base import ChatModel, JsonSchema, ModelCall

JUDGE_SCHEMA: JsonSchema = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "reason": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "reason", "supported"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}

NOTHING_CITED = "The answer cites no chunk it was given, so none of its claims is supported."


class JudgeError(Exception):
    """The judge's reply wasn't the JSON the judge schema asks for."""


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: str
    reason: str
    supported: bool


class Judgement(BaseModel):
    """The judge's verdict on one answer."""

    model_config = ConfigDict(frozen=True)

    claims: list[ClaimVerdict]
    faithfulness: float | None
    """Supported claims / claims. 0.0 when the answer cites no chunk it was given;
    None when the judge found no claims to check."""
    note: str | None = None
    """Why the answer wasn't judged claim by claim, if it wasn't."""
    prompt_sha256: str
    call: ModelCall | None
    """None when the judge wasn't asked."""

    @property
    def unsupported(self) -> list[ClaimVerdict]:
        return [verdict for verdict in self.claims if not verdict.supported]


class _JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimVerdict]


def judge_prompt() -> str:
    return (resources.files("rag_eval_lab") / "prompts" / "judge.md").read_text("utf-8")


def judge_answer(answer: Answer, chunk_texts: dict[str, str], judge: ChatModel) -> Judgement:
    """Ask `judge` which of the answer's claims its validly cited chunks support.

    `chunk_texts` maps chunk ids to their text and must hold every chunk the
    answer was given. An answer that cites none of them isn't sent to the
    judge: nothing supports it, so its faithfulness is 0.

    Raises ProviderError if the call fails, or JudgeError if the reply isn't valid JSON.
    """
    system = judge_prompt()
    prompt_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()
    cited = [citation.chunk_id for citation in answer.citations if citation.valid]
    if not cited:
        return Judgement(
            claims=[], faithfulness=0.0, note=NOTHING_CITED, prompt_sha256=prompt_hash, call=None
        )

    user = build_judge_message(answer, {chunk_id: chunk_texts[chunk_id] for chunk_id in cited})
    response = judge.complete(system, user, JUDGE_SCHEMA)
    claims = _parse_reply(response.text).claims
    return Judgement(
        claims=claims,
        faithfulness=sum(v.supported for v in claims) / len(claims) if claims else None,
        note=None if claims else "The judge found no claims to check.",
        prompt_sha256=prompt_hash,
        call=response.call,
    )


def build_judge_message(answer: Answer, cited_chunks: dict[str, str]) -> str:
    """The cited chunks, then the question and the answer with its citations."""
    parts = [
        f'<chunk id="{chunk_id}">\n{text.strip()}\n</chunk>'
        for chunk_id, text in cited_chunks.items()
    ]
    return "\n\n".join(parts) + f"\n\nQuestion: {answer.question}\n\nAnswer: {answer.text}"


def _parse_reply(text: str) -> _JudgeReply:
    try:
        return _JudgeReply.model_validate(model_json.loads(text))
    except (json.JSONDecodeError, ValidationError) as error:
        excerpt = text if len(text) <= 300 else text[:300] + "..."
        raise JudgeError(f"The judge's reply wasn't the expected JSON: {excerpt!r}") from error
