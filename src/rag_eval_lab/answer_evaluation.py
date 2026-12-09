"""Evaluate whole answers over the labelled question set (R8.2, R8.3, R9.1).

Each question goes through the same pipeline `ask` uses: first-stage
retrieval, optional reranking, the top k chunks to the answer model. The judge
then checks the answer's claims against the chunks it cites, and the question
gets a failure type, or passes.

This runs in two passes: every question is answered first, then every answer
is judged. Two local models that don't fit on the GPU together are then each
loaded once, instead of being swapped for every question (see
docs/decisions/018-two-pass-evaluation.md).

The first stage always fetches `candidates` results (N), even without
reranking, so "a labelled chunk was retrieved but ranked below the cut-off"
(ranking_miss) means the same thing with reranking on or off.

A question whose answer can't be generated (a reply that breaks the schema, a
refusal, a timeout) is recorded with its error and the run goes on; such
questions are counted, but left out of the metrics. If the provider itself is
unavailable, the run stops.

Both models are reset before each pass, and their temperature and seed are
recorded with the result, so a report says whether rerunning it should give
the same answers.
"""

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.answer_metrics import (
    abstention_precision,
    abstention_recall,
    citation_validity,
    mean_faithfulness,
)
from rag_eval_lab.answering import Answer, AnswerError, answer_question, system_prompt
from rag_eval_lab.config import IndexingSettings, ProviderName, RetrievalMode, Sampling
from rag_eval_lab.dataset import EvalDataset, EvalQuestion, QuestionType
from rag_eval_lab.evaluation import RetrievedChunk
from rag_eval_lab.failures import FAILURE_TYPES, Classification, FailureType, classify
from rag_eval_lab.judging import JudgeError, Judgement, judge_answer, judge_prompt
from rag_eval_lab.metrics import mean
from rag_eval_lab.providers.base import (
    ChatModel,
    GpuPlacement,
    ModelCall,
    ProviderError,
    ProviderUnavailableError,
)
from rag_eval_lab.reranking import Reranker, rerank
from rag_eval_lab.retrieval import Hit, RetrievalResult, Searcher


class ModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    model: str
    sampling: Sampling = Sampling()
    """The temperature and seed it used; None where it kept the model's default."""
    gpu: GpuPlacement | None = None
    """How much of a local model was in GPU memory during its pass; None if unknown."""

    @property
    def label(self) -> str:
        """e.g. "qwen3:8b via ollama"."""
        return f"{self.model} via {self.provider}"


class QuestionOutcome(BaseModel):
    """What happened to one question, from retrieval to failure type."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    question: str
    type: QuestionType
    relevant: list[str]
    candidate_ranks: dict[str, int]
    """First-stage rank of each labelled chunk found among the N candidates."""
    retrieved: list[RetrievedChunk]
    """The chunks given to the answer model, with ranks and scores."""
    answer: Answer | None
    """None if the answer couldn't be generated (see `error`)."""
    judgement: Judgement | None
    """None for abstentions, failed answers, and answers the judge couldn't check."""
    classification: Classification | None
    """None if the answer couldn't be generated."""
    error: str | None = None
    judge_error: str | None = None
    retrieval_ms: float
    generation_ms: float
    judge_ms: float

    @property
    def latency_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms + self.judge_ms


class AnswerSummary(BaseModel):
    """Answer metrics, failure counts, latency and cost for a run (R8.2, R8.3, R9.1)."""

    model_config = ConfigDict(frozen=True)

    questions: int
    answered: int
    abstained: int
    errors: int
    """Questions whose answer couldn't be generated; left out of every metric below."""
    judge_errors: int
    citations: int
    citation_validity: float | None
    uncited_answers: int
    judged_answers: int
    faithfulness: float | None
    abstention_precision: float | None
    abstention_recall: float | None
    failures: dict[FailureType, int]
    """Primary failure type counts, every type listed, zeros included."""
    passed: int
    mean_latency_ms: float
    total_latency_ms: float
    mean_retrieval_ms: float
    mean_generation_ms: float
    mean_judge_ms: float
    """Per judged answer: abstentions aren't judged."""
    answer_input_tokens: int
    answer_output_tokens: int
    judge_input_tokens: int
    judge_output_tokens: int
    answer_cost_usd: float | None
    """None if any call's cost is unknown (a model without configured prices)."""
    judge_cost_usd: float | None

    @property
    def failed(self) -> int:
        return sum(self.failures.values())

    @property
    def total_cost_usd(self) -> float | None:
        if self.answer_cost_usd is None or self.judge_cost_usd is None:
            return None
        return self.answer_cost_usd + self.judge_cost_usd


class AnswerEvalResult(BaseModel):
    """One configuration's answer evaluation: what it ran with, and how it did."""

    model_config = ConfigDict(frozen=True)

    mode: RetrievalMode
    k: int
    candidates: int
    reranker: str | None
    answer_model: ModelInfo
    judge: ModelInfo
    """Stated in every report: a weaker judge makes faithfulness less trustworthy (R11.4)."""
    answer_prompt_sha256: str
    judge_prompt_sha256: str
    summary: AnswerSummary
    questions: list[QuestionOutcome]

    @property
    def judge_is_answer_model(self) -> bool:
        return self.judge.label == self.answer_model.label


@dataclass(frozen=True)
class AnswerPipeline:
    """What `ask` would do: retrieval mode and k, and the optional reranker."""

    mode: RetrievalMode
    k: int
    candidates: int
    """How many first-stage results (N) are fetched, and reranked if there's a reranker."""
    indexing: IndexingSettings
    reranker: Reranker | None = None


Pass = Literal["answer", "judge"]

ProgressCallback = Callable[[Pass, int, int, QuestionOutcome], None]
"""Called after each question in each pass with the pass, the question's 1-based
position, the total, and its outcome so far."""


def evaluate_answers(
    dataset: EvalDataset,
    searcher: Searcher,
    pipeline: AnswerPipeline,
    answer_model: ChatModel,
    judge: ChatModel,
    clock: Callable[[], float] = time.perf_counter,
    on_progress: ProgressCallback | None = None,
) -> AnswerEvalResult:
    """Answer every question, then judge and classify every answer.

    Raises ProviderUnavailableError if either model's provider stops being available.
    """
    depth = max(pipeline.candidates, pipeline.k)
    total = len(dataset.questions)
    if dataset.questions:
        # Untimed, so loading the retrieval models isn't counted against the first question.
        _final_chunks(
            searcher.retrieve(dataset.questions[0].question, pipeline.mode, depth), pipeline
        )

    _reset(answer_model, judge)
    answered: list[_Answered] = []
    for position, question in enumerate(dataset.questions, start=1):
        answered.append(_answer(question, searcher, pipeline, depth, answer_model, clock))
        if on_progress is not None:
            on_progress("answer", position, total, answered[-1].outcome)
    answer_gpu = answer_model.placement()

    _reset(answer_model, judge)
    outcomes = []
    for position, item in enumerate(answered, start=1):
        outcomes.append(_judge(item, depth, judge, clock))
        if on_progress is not None:
            on_progress("judge", position, total, outcomes[-1])
    judge_gpu = judge.placement()

    return AnswerEvalResult(
        mode=pipeline.mode,
        k=pipeline.k,
        candidates=depth,
        reranker=pipeline.reranker.model_name if pipeline.reranker else None,
        answer_model=_model_info(answer_model, answer_gpu),
        judge=_model_info(judge, judge_gpu),
        answer_prompt_sha256=_sha256(system_prompt()),
        judge_prompt_sha256=_sha256(judge_prompt()),
        summary=summarize_answers(outcomes),
        questions=outcomes,
    )


def _model_info(model: ChatModel, gpu: GpuPlacement | None) -> ModelInfo:
    return ModelInfo(provider=model.provider, model=model.model, sampling=model.sampling, gpu=gpu)


def _reset(*models: ChatModel) -> None:
    """Start a pass with no model loaded: an empty prompt cache, and the GPU free for
    the model the pass needs."""
    for model in models:
        model.reset()


@dataclass(frozen=True)
class _Answered:
    """A question after the answer pass: its outcome so far (not yet judged or
    classified), and the text of each chunk the model saw, for the judge."""

    outcome: QuestionOutcome
    chunk_texts: dict[str, str]


def _answer(
    question: EvalQuestion,
    searcher: Searcher,
    pipeline: AnswerPipeline,
    depth: int,
    answer_model: ChatModel,
    clock: Callable[[], float],
) -> _Answered:
    start = clock()
    candidates = searcher.retrieve(question.question, pipeline.mode, depth)
    final = _final_chunks(candidates, pipeline)
    retrieval_ms = (clock() - start) * 1000
    relevant = question.relevant_ids
    candidate_ranks = {h.chunk.id: h.rank for h in candidates.hits if h.chunk.id in relevant}

    start = clock()
    answer, error = None, None
    try:
        answer = answer_question(question.question, final, answer_model)
    except ProviderUnavailableError:
        raise
    except (ProviderError, AnswerError) as failure:
        error = str(failure)
    generation_ms = (clock() - start) * 1000

    outcome = QuestionOutcome(
        question_id=question.id,
        question=question.question,
        type=question.type,
        relevant=sorted(relevant),
        candidate_ranks=candidate_ranks,
        retrieved=[_retrieved_chunk(hit) for hit in final.hits],
        answer=answer,
        judgement=None,
        classification=None,
        error=error,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        judge_ms=0.0,
    )
    return _Answered(outcome, {hit.chunk.id: hit.chunk.text for hit in final.hits})


def _judge(
    item: _Answered, depth: int, judge: ChatModel, clock: Callable[[], float]
) -> QuestionOutcome:
    """Judge the answer if it makes claims, then classify the question."""
    outcome, answer = item.outcome, item.outcome.answer
    if answer is None:
        return outcome

    judgement, judge_error = None, None
    start = clock()
    if answer.status == "answered":
        try:
            judgement = judge_answer(answer, item.chunk_texts, judge)
        except ProviderUnavailableError:
            raise
        except (ProviderError, JudgeError) as error:
            judge_error = str(error)
    judge_ms = (clock() - start) * 1000

    relevant = set(outcome.relevant)
    classification = classify(relevant, outcome.candidate_ranks, depth, answer, judgement)
    return outcome.model_copy(
        update={
            "judgement": judgement,
            "classification": classification,
            "judge_error": judge_error,
            "judge_ms": judge_ms,
        }
    )


def _final_chunks(candidates: RetrievalResult, pipeline: AnswerPipeline) -> RetrievalResult:
    """The top k after reranking, or the first-stage top k without a reranker."""
    if pipeline.reranker is not None:
        return rerank(candidates, pipeline.reranker, pipeline.k, pipeline.indexing)
    return candidates.model_copy(update={"hits": candidates.hits[: pipeline.k], "k": pipeline.k})


def _retrieved_chunk(hit: Hit) -> RetrievedChunk:
    return RetrievedChunk(
        rank=hit.rank,
        chunk_id=hit.chunk.id,
        score=hit.score,
        component_ranks=hit.component_ranks,
        retrieval_rank=hit.retrieval_rank,
    )


def summarize_answers(outcomes: list[QuestionOutcome]) -> AnswerSummary:
    """Metrics over the questions that got an answer; errors are only counted."""
    done = [o for o in outcomes if o.answer is not None]
    answers = [o.answer for o in done if o.answer is not None]
    answered = [a for a in answers if a.status == "answered"]
    judgements = [o.judgement for o in done if o.judgement is not None]
    can_answer = [bool(o.relevant) for o in done]
    abstained = [a.status == "not_found" for a in answers]
    primary = [o.classification.failure for o in done if o.classification is not None]
    answer_calls = [a.call for a in answers if a.call is not None]
    judge_calls = [j.call for j in judgements if j.call is not None]
    return AnswerSummary(
        questions=len(outcomes),
        answered=len(answered),
        abstained=len(answers) - len(answered),
        errors=len(outcomes) - len(done),
        judge_errors=sum(o.judge_error is not None for o in outcomes),
        citations=sum(len(a.citations) for a in answered),
        citation_validity=citation_validity(answered),
        uncited_answers=sum(a.uncited for a in answered),
        judged_answers=sum(j.faithfulness is not None for j in judgements),
        faithfulness=mean_faithfulness(judgements),
        abstention_precision=abstention_precision(can_answer, abstained),
        abstention_recall=abstention_recall(can_answer, abstained),
        failures={failure: primary.count(failure) for failure in FAILURE_TYPES},
        passed=primary.count(None),
        mean_latency_ms=mean([o.latency_ms for o in outcomes]),
        total_latency_ms=sum(o.latency_ms for o in outcomes),
        mean_retrieval_ms=mean([o.retrieval_ms for o in outcomes]),
        mean_generation_ms=mean([o.generation_ms for o in outcomes]),
        mean_judge_ms=mean([o.judge_ms for o in done if o.judgement is not None]),
        answer_input_tokens=sum(c.input_tokens for c in answer_calls),
        answer_output_tokens=sum(c.output_tokens for c in answer_calls),
        judge_input_tokens=sum(c.input_tokens for c in judge_calls),
        judge_output_tokens=sum(c.output_tokens for c in judge_calls),
        answer_cost_usd=_total_cost(answer_calls),
        judge_cost_usd=_total_cost(judge_calls),
    )


def _total_cost(calls: list[ModelCall]) -> float | None:
    """Unknown if any call's cost is unknown: a partial sum would look like a real total."""
    costs = [call.cost_usd for call in calls]
    if any(cost is None for cost in costs):
        return None
    return sum(cost for cost in costs if cost is not None)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
