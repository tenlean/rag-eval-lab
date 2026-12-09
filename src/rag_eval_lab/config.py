"""Load settings from `rag.toml` and apply command-line overrides.

All configuration lives in one TOML file (N2). Each section maps to a Pydantic
model, so a typo or an invalid value fails loudly at startup instead of
silently falling back to a default.

A file can start with `extends = "<path>"` to take every setting from another
file and change only a few, e.g. a variant of rag.toml with reranking off
(see docs/decisions/015-comparing-configurations.md).
"""

import tomllib
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_eval_lab.metrics import NDCG_K

DEFAULT_CONFIG_PATH = Path("rag.toml")


class ConfigError(Exception):
    """Raised when the configuration file is missing or invalid."""


class PathSettings(BaseModel):
    """Where generated files are written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index_dir: Path = Path("index")


class ChunkingSettings(BaseModel):
    """How documents are split into chunks. Sizes are in characters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        return self


DeviceSetting = Literal["auto", "cpu", "cuda"]


class ComputeSettings(BaseModel):
    """Where the neural models (embedding, reranking) run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: DeviceSetting = "auto"
    """"auto" uses an NVIDIA GPU when one is usable, otherwise the CPU."""


class EmbeddingSettings(BaseModel):
    """Which model turns text into vectors.

    The model has no default here: it must be named in rag.toml, so the code
    never hard-codes one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["sentence-transformers"] = "sentence-transformers"
    model: str = Field(min_length=1)
    batch_size: int = Field(default=32, gt=0)
    query_instruction: str = ""
    """Text put in front of every query (not documents). Some models, such as
    BGE, are trained to expect one."""


class IndexingSettings(BaseModel):
    """What text is indexed for each chunk, for both vector and keyword search."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    include_heading_path: bool = True
    """Put the chunk's heading path in front of its text before indexing."""


SingleRetrievalMode = Literal["vector", "bm25"]
RetrievalMode = Literal["vector", "bm25", "hybrid"]


class RetrievalSettings(BaseModel):
    """How chunks are found for a question (R4.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: RetrievalMode = "vector"
    k: int = Field(default=5, gt=0)
    """How many chunks to return."""
    bm25_k1: float = Field(default=1.2, ge=0)
    """How quickly repeated words stop adding to a BM25 score."""
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    """How strongly BM25 penalizes long chunks (0 = not at all, 1 = fully)."""
    hybrid_candidates: int = Field(default=50, gt=0)
    """In hybrid mode, how many results each retriever contributes before fusion."""
    rrf_k: int = Field(default=60, gt=0)
    """Reciprocal rank fusion constant: higher values flatten the gap between ranks."""

    @model_validator(mode="after")
    def enough_hybrid_candidates(self) -> Self:
        if self.hybrid_candidates < self.k:
            raise ValueError(
                f"hybrid_candidates ({self.hybrid_candidates}) must be at least k ({self.k})"
            )
        return self


class Sampling(BaseModel):
    """How a model picks each next token. None leaves the model's own default.

    `eval` sets both so that a rerun gives the same answers and verdicts, and a
    difference between two configurations isn't sampling noise (see
    docs/decisions/016-repeatable-eval-runs.md).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float | None = Field(default=None, ge=0)
    """0 always picks the most likely token, so the same prompt gives the same reply."""
    seed: int | None = None
    """Fixes the random choices left when the temperature is above 0."""


class EvalSettings(BaseModel):
    """The labelled evaluation set and how it's used."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: Path = Path("data/eval/uv-docs-v1.jsonl")
    review_k: int = Field(default=5, gt=0)
    """How many unlabelled top results `rag review` shows, to help spot missing labels."""
    modes: list[RetrievalMode] = Field(default=["vector", "bm25", "hybrid"], min_length=1)
    """Retrieval modes `rag eval` compares."""
    ks: list[int] = Field(default=[1, 3, 5, 10], min_length=1)
    """The k values for recall@k (R8.1)."""
    runs_dir: Path = Path("runs")
    """Where each eval run's results file is written (git-ignored)."""
    sampling: Sampling = Sampling()
    """For the answer model and the judge during `eval` (not `ask`)."""

    @model_validator(mode="after")
    def ks_are_positive_and_sorted(self) -> Self:
        if any(k <= 0 for k in self.ks) or self.ks != sorted(set(self.ks)):
            raise ValueError(f"ks must be positive, unique and ascending, got {self.ks}")
        return self


class RerankSettings(BaseModel):
    """The cross-encoder that re-scores the top retrieved candidates (R5).

    The model has no default here, like the embedding model: it must be named in
    rag.toml. `eval` compares every mode with and without reranking whenever a
    model is set; `enabled` only decides whether `ask` reranks by default.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    model: str | None = None
    candidates: int = Field(default=30, gt=0)
    """How many first-stage results (N) the reranker re-scores."""
    batch_size: int = Field(default=32, gt=0)

    @model_validator(mode="after")
    def enabled_needs_a_model(self) -> Self:
        if self.enabled and not self.model:
            raise ValueError("rerank.enabled is true, but no rerank.model is set")
        return self


ProviderName = Literal["anthropic", "ollama"]


class GenerationSettings(BaseModel):
    """Which model provider writes answers (R6, R11.2).

    The model itself is set in the provider's own section, so switching provider
    with `--provider` also switches to that provider's model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName = "ollama"
    max_tokens: int = Field(default=4096, gt=0)
    """The most tokens the model may generate per answer, thinking included."""
    timeout_seconds: float = Field(default=120, gt=0)


class OllamaSettings(BaseModel):
    """A local model served by Ollama. The server address comes from OLLAMA_HOST,
    or Ollama's default (http://localhost:11434) when it isn't set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    think: bool = False
    """Let models that can reason before answering (such as qwen3) do so: often
    better answers, but several times slower."""
    context_tokens: int = Field(default=8192, gt=0)
    """The context window Ollama allocates. Ollama silently drops the start of a
    prompt that doesn't fit, so this must cover the prompt plus the answer."""


class TokenPrices(BaseModel):
    """US dollars per million tokens."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_write: float = Field(ge=0)
    cache_read: float = Field(ge=0)


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class AnthropicSettings(BaseModel):
    """Claude, through the Anthropic API. The key comes from ANTHROPIC_API_KEY."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    effort: Effort = "low"
    """How much the model thinks before answering; higher costs more and takes longer."""
    fallbacks: bool = True
    """If Claude's safety classifiers decline a request, let the API retry it on
    a model Anthropic picks, instead of returning the refusal."""
    prices: dict[str, TokenPrices] = {}
    """Per model name. A call to a model without prices has an unknown cost."""


class JudgeSettings(BaseModel):
    """The model that checks whether answers are supported by their citations
    (R8.2). It is set apart from the answer model, so the same judge can score
    different answer models (R11.4). Its other settings, such as Ollama's
    context size or Claude's prices, come from the provider's own section."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName = "ollama"
    model: str = Field(min_length=1)


class Settings(BaseModel):
    """All settings for a run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paths: PathSettings = PathSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    compute: ComputeSettings = ComputeSettings()
    embedding: EmbeddingSettings
    indexing: IndexingSettings = IndexingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    rerank: RerankSettings = RerankSettings()
    eval: EvalSettings = EvalSettings()
    generation: GenerationSettings = GenerationSettings()
    ollama: OllamaSettings | None = None
    anthropic: AnthropicSettings | None = None
    judge: JudgeSettings | None = None

    @model_validator(mode="after")
    def enough_rerank_candidates(self) -> Self:
        """The reranker can only return what it was given, so N must cover every k used."""
        if self.rerank.model is None:
            return self
        needed = max(self.retrieval.k, *self.eval.ks, NDCG_K)
        if self.rerank.candidates < needed:
            raise ValueError(
                f"rerank.candidates ({self.rerank.candidates}) must be at least {needed}, "
                "the largest k used by ask and eval (including nDCG@10)"
            )
        return self


def load_settings(
    path: Path = DEFAULT_CONFIG_PATH, overrides: dict[str, dict[str, Any]] | None = None
) -> Settings:
    """Read settings from a TOML file, then apply overrides (usually CLI flags).

    `overrides` is keyed by section, e.g. `{"chunking": {"chunk_size": 500}}`.
    Values that are None are ignored, so unset CLI flags can be passed straight through.
    """
    raw = _read_config(path, chain=[])
    merged = _merge_overrides(raw, overrides or {})
    try:
        return Settings.model_validate(merged)
    except ValidationError as error:
        raise ConfigError(f"Invalid settings in {path}:\n{error}") from error


def _read_config(path: Path, chain: list[Path]) -> dict[str, Any]:
    """The file's settings, on top of those of the file it `extends`, if any.

    `extends` is resolved relative to the file that contains it.
    """
    if path.resolve() in chain:
        cycle = " -> ".join(str(p) for p in [*chain, path.resolve()])
        raise ConfigError(f"Config files extend each other in a loop: {cycle}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        with path.open("rb") as file:
            raw = tomllib.load(file)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Could not parse {path}: {error}") from error

    base = raw.pop("extends", None)
    if base is None:
        return raw
    if not isinstance(base, str):
        raise ConfigError(f"In {path}, extends must be a path to another config file")
    return _deep_merge(_read_config(path.parent / base, [*chain, path.resolve()]), raw)


def _deep_merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """`base` with `changes` applied: tables are merged key by key, other values replaced."""
    merged = dict(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _merge_overrides(raw: dict[str, Any], overrides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = {section: dict(values) for section, values in raw.items()}
    for section, values in overrides.items():
        for key, value in values.items():
            if value is not None:
                merged.setdefault(section, {})[key] = value
    return merged
