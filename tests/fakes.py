"""Test doubles that stand in for real models, so tests run offline and fast."""

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from rag_eval_lab.config import ProviderName, Sampling
from rag_eval_lab.embedding import Vector, Vectors
from rag_eval_lab.providers.base import ChatResponse, GpuPlacement, JsonSchema, ModelCall


class FakeEmbedder:
    """A deterministic bag-of-words embedder.

    Each lowercase word is hashed into one of `dimension` slots and the counts
    are normalized to unit length. Texts that share words get similar vectors,
    which is enough to test retrieval without a real model.
    """

    def __init__(self, model_name: str = "fake-model", dimension: int = 64) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.embedded_documents: list[str] = []
        """Every document text embedded so far, to check what was (re)embedded."""

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        return "cpu"

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        self.embedded_documents.extend(texts)
        rows = [self._embed(text) for text in texts]
        return np.array(rows, dtype=np.float32).reshape(len(rows), self._dimension)

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)

    def _embed(self, text: str) -> Vector:
        vector = np.zeros(self._dimension, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self._dimension
            vector[slot] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector


class FakeReranker:
    """Scores a text by how many distinct query words it contains. Deterministic and instant."""

    def __init__(self, model_name: str = "fake-reranker") -> None:
        self._model_name = model_name
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return "cpu"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        query_words = set(re.findall(r"\w+", query.lower()))
        return [float(len(query_words & set(re.findall(r"\w+", t.lower())))) for t in texts]


class FakeChatModel:
    """Replies with canned text and records every request, like a real ChatModel
    but offline and free."""

    def __init__(
        self,
        reply: str = '{"status": "not_found", "answer": "Nothing."}',
        sampling: Sampling | None = None,
        gpu: GpuPlacement | None = None,
    ) -> None:
        self.reply = reply
        self._sampling = sampling or Sampling()
        self.gpu = gpu
        self.resets = 0
        self.requests: list[tuple[str, str, JsonSchema]] = []

    @property
    def provider(self) -> ProviderName:
        return "ollama"

    @property
    def model(self) -> str:
        return "fake-chat-model"

    @property
    def sampling(self) -> Sampling:
        return self._sampling

    def reset(self) -> None:
        self.resets += 1

    def placement(self) -> GpuPlacement | None:
        return self.gpu

    def complete(self, system: str, user: str, schema: JsonSchema) -> ChatResponse:
        self.requests.append((system, user, schema))
        return ChatResponse(
            text=self.reply,
            call=ModelCall(
                provider=self.provider,
                model=self.model,
                served_by=self.model,
                input_tokens=len(system.split()) + len(user.split()),
                output_tokens=len(self.reply.split()),
                latency_ms=12.5,
                cost_usd=0.0,
            ),
        )


class ScriptedChatModel:
    """Replies according to which question the request is about: the reply for the
    first key found in the user message. An exception as a reply is raised."""

    def __init__(
        self,
        replies: dict[str, str | Exception],
        model: str = "scripted-model",
        cost_usd: float | None = 0.0,
        sampling: Sampling | None = None,
        gpu: GpuPlacement | None = None,
    ) -> None:
        self.replies = replies
        self._model = model
        self.cost_usd = cost_usd
        self._sampling = sampling or Sampling()
        self.gpu = gpu
        self.requests: list[str] = []
        self.resets = 0

    @property
    def provider(self) -> ProviderName:
        return "ollama"

    @property
    def model(self) -> str:
        return self._model

    @property
    def sampling(self) -> Sampling:
        return self._sampling

    def reset(self) -> None:
        self.resets += 1

    def placement(self) -> GpuPlacement | None:
        return self.gpu

    def complete(self, system: str, user: str, schema: JsonSchema) -> ChatResponse:
        self.requests.append(user)
        reply = next(reply for key, reply in self.replies.items() if key in user)
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(
            text=reply,
            call=ModelCall(
                provider=self.provider,
                model=self.model,
                served_by=self.model,
                input_tokens=100,
                output_tokens=10,
                latency_ms=5.0,
                cost_usd=self.cost_usd,
            ),
        )
