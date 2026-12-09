"""Tests for evaluating whole answers (R8.2, R8.3, R9.1, R11.4)."""

import itertools
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import pytest
from fakes import ScriptedChatModel

from rag_eval_lab.answer_evaluation import (
    AnswerEvalResult,
    AnswerPipeline,
    QuestionOutcome,
    evaluate_answers,
)
from rag_eval_lab.config import ChunkingSettings, IndexingSettings, RetrievalMode, Sampling
from rag_eval_lab.dataset import ChunkLabel, DatasetMeta, EvalDataset, EvalQuestion
from rag_eval_lab.models import Chunk
from rag_eval_lab.providers.base import (
    ChatResponse,
    GpuPlacement,
    JsonSchema,
    ModelRefusedError,
    ProviderUnavailableError,
)
from rag_eval_lab.retrieval import Hit, RetrievalResult
from rag_eval_lab.runs import Comparison, DatasetInfo, RunInfo, RunResult
from rag_eval_lab.summary import format_answers, format_comparison

META = DatasetMeta(
    name="test", version=1, corpus="test", corpus_dir="x", chunking=ChunkingSettings()
)

# id: (labelled chunks, first-stage ranking). k = 2 chunks reach the model, from N = 4.
QUESTIONS: dict[str, tuple[list[str], list[str]]] = {
    "q1": (["a"], ["a", "x", "y", "z"]),  # passes
    "q2": (["c"], ["x", "y", "z", "c"]),  # c is #4: ranking_miss
    "q3": ([], ["x", "y"]),  # unanswerable, answered: false_answer
    "q4": (["w"], ["x", "y", "z", "b"]),  # w isn't a candidate: retrieval_miss
    "q5": (["a"], ["a", "x"]),  # had a, said not found: false_abstain
    "q6": (["a"], ["a", "x"]),  # cites zz: invalid_citation
    "q7": (["a"], ["a", "x"]),  # one claim unsupported: unsupported_claim
    "q8": (["a"], ["a", "x"]),  # the reply breaks the schema: an error
    "q9": ([], ["x", "y"]),  # unanswerable, not found: passes
}
DATASET = EvalDataset(
    meta=META,
    questions=[
        EvalQuestion(
            id=qid,
            question=f"question {qid}",
            type="factual" if relevant else "unanswerable",
            relevant_chunks=[ChunkLabel(chunk_id=c, text_sha256="-") for c in relevant],
            reference_answer="-",
        )
        for qid, (relevant, _) in QUESTIONS.items()
    ],
)


def answered(text: str) -> str:
    return json.dumps({"status": "answered", "answer": text})


NOT_FOUND = json.dumps({"status": "not_found", "answer": "Not covered."})


def verdicts(*supported: bool) -> str:
    return json.dumps(
        {"claims": [{"claim": "c", "reason": "r", "supported": s} for s in supported]}
    )


def on(question_id: str) -> str:
    return f"Question: question {question_id}"


ANSWERS: dict[str, str | Exception] = {
    on("q1"): answered("A [c:a]."),
    on("q2"): NOT_FOUND,
    on("q3"): answered("X [c:x]."),
    on("q4"): NOT_FOUND,
    on("q5"): NOT_FOUND,
    on("q6"): answered("A [c:a][c:zz]."),
    on("q7"): answered("A [c:a]. B [c:a]."),
    on("q8"): "garbage",
    on("q9"): NOT_FOUND,
}
VERDICTS: dict[str, str | Exception] = {
    on("q1"): verdicts(True),
    on("q3"): verdicts(True),
    on("q6"): verdicts(True),
    on("q7"): verdicts(True, False),
}


class FakeSearcher:
    def __init__(self) -> None:
        self.requests: list[int] = []

    def retrieve(self, query: str, mode: RetrievalMode, k: int) -> RetrievalResult:
        self.requests.append(k)
        ranking = QUESTIONS[query.removeprefix("question ")][1]
        hits = [
            Hit(rank=rank, score=1 / rank, chunk=_chunk(chunk_id))
            for rank, chunk_id in enumerate(ranking[:k], start=1)
        ]
        return RetrievalResult(query=query, mode=mode, k=k, hits=hits)


class ReversingReranker:
    """Puts the first-stage list in reverse order."""

    model_name = "reversing-reranker"
    device = "cpu"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(i) for i in range(len(texts))]


def _chunk(chunk_id: str) -> Chunk:
    return Chunk(
        id=chunk_id, source="s", index=0, heading_path=(), start=0, end=1, text=f"text {chunk_id}"
    )


def ticking_clock() -> Callable[[], float]:
    """Advances 1 ms every time it's read."""
    readings = itertools.count(0.0, 0.001)
    return lambda: next(readings)


RUN_INFO = RunInfo(
    timestamp=datetime(2026, 12, 9, tzinfo=UTC),
    git_commit=None,
    git_dirty=None,
    dataset=DatasetInfo(path="x.jsonl", name="test", version=1, sha256="-", questions=9, checked=9),
    settings={},
)
PIPELINE = AnswerPipeline(mode="hybrid", k=2, candidates=4, indexing=IndexingSettings())


def evaluate(
    answers: dict[str, str | Exception] = ANSWERS,
    judge: ScriptedChatModel | None = None,
    pipeline: AnswerPipeline = PIPELINE,
    searcher: FakeSearcher | None = None,
) -> AnswerEvalResult:
    return evaluate_answers(
        DATASET,
        searcher or FakeSearcher(),
        pipeline,
        ScriptedChatModel(answers, model="answer-model"),
        judge or ScriptedChatModel(VERDICTS, model="judge-model"),
        clock=ticking_clock(),
    )


def outcome(result: AnswerEvalResult, question_id: str) -> QuestionOutcome:
    return next(q for q in result.questions if q.question_id == question_id)


def test_every_failure_type_is_found_and_counted() -> None:
    """R9.1: each failed question gets exactly one primary type; passes and errors are apart."""
    result = evaluate()

    primary = {
        q.question_id: q.classification and q.classification.failure for q in result.questions
    }
    assert primary == {
        "q1": None,
        "q2": "ranking_miss",
        "q3": "false_answer",
        "q4": "retrieval_miss",
        "q5": "false_abstain",
        "q6": "invalid_citation",
        "q7": "unsupported_claim",
        "q8": None,
        "q9": None,
    }
    summary = result.summary
    assert summary.failures == {
        "retrieval_miss": 1, "ranking_miss": 1, "false_abstain": 1,
        "false_answer": 1, "invalid_citation": 1, "unsupported_claim": 1,
    }  # fmt: skip
    assert (summary.failed, summary.passed, summary.errors) == (6, 2, 1)


def test_answer_metrics_match_hand_computation() -> None:
    """R8.2, over the 8 questions that got an answer (q8 errored):

    citations: q1 1, q3 1, q6 2 (zz invalid), q7 1 -> validity 4/5 = 0.8
    faithfulness: q1 1, q3 1, q6 1, q7 1/2 -> 3.5 / 4 = 0.875
    abstained: q2, q4, q5, q9; only q9 is unanswerable -> precision 1/4
    unanswerable: q3, q9; q9 abstained -> recall 1/2
    """
    summary = evaluate().summary

    assert (summary.answered, summary.abstained) == (4, 4)
    assert summary.citations == 5
    assert summary.citation_validity == pytest.approx(0.8)
    assert summary.judged_answers == 4
    assert summary.faithfulness == pytest.approx(0.875)
    assert summary.abstention_precision == pytest.approx(0.25)
    assert summary.abstention_recall == pytest.approx(0.5)
    assert summary.uncited_answers == 0


def test_latency_tokens_and_cost_per_question_and_in_total() -> None:
    """R8.3: every clock read is 1 ms, so each stage takes 1 ms; q8 has no judge step.

    Answer calls: 8 (q8's reply arrived but was unusable, so it isn't counted).
    Judge calls: 4, one per answer. Each fake call is 100 tokens in, 10 out.
    """
    result = evaluate()
    summary = result.summary

    q1 = outcome(result, "q1")
    assert (q1.retrieval_ms, q1.generation_ms, q1.judge_ms) == pytest.approx((1, 1, 1))
    assert outcome(result, "q8").latency_ms == pytest.approx(2)
    assert summary.total_latency_ms == pytest.approx(8 * 3 + 2)
    assert summary.mean_judge_ms == pytest.approx(1)
    assert (summary.answer_input_tokens, summary.answer_output_tokens) == (800, 80)
    assert (summary.judge_input_tokens, summary.judge_output_tokens) == (400, 40)
    assert summary.total_cost_usd == 0.0


def test_unknown_cost_of_any_call_makes_the_total_unknown() -> None:
    """R8.3: a partial sum would look like a real total."""
    judge = ScriptedChatModel(VERDICTS, model="judge-model", cost_usd=None)

    summary = evaluate(judge=judge).summary

    assert summary.answer_cost_usd == 0.0
    assert summary.judge_cost_usd is None
    assert summary.total_cost_usd is None


def test_result_states_the_answer_model_and_the_judge() -> None:
    """R11.4: every result says which judge scored it."""
    result = evaluate()

    assert result.answer_model.label == "answer-model via ollama"
    assert result.judge.label == "judge-model via ollama"
    assert not result.judge_is_answer_model
    assert len(result.judge_prompt_sha256) == 64


FIXED = Sampling(temperature=0.0, seed=42)


def test_result_records_each_models_temperature_and_seed() -> None:
    """R8.4: the result says how each model sampled, so a reader knows whether a
    rerun should give the same answers."""
    result = evaluate(judge=ScriptedChatModel(VERDICTS, model="judge-model", sampling=FIXED))

    assert result.answer_model.sampling == Sampling()
    assert result.judge.sampling == FIXED
    assert (
        "Sampling: the model's defaults (reruns may differ) for the answers, "
        "temperature 0, seed 42 for the judge." in format_answers(result)
    )


def test_comparison_states_the_sampling_once_or_per_side() -> None:
    """R8.5: a comparison says whether both sides sampled the same way."""
    fixed_judge = ScriptedChatModel(VERDICTS, model="judge-model", sampling=FIXED)
    run_a = RunResult(run=RUN_INFO, modes=[], answers=evaluate())
    run_b = RunResult(run=RUN_INFO, modes=[], answers=evaluate(judge=fixed_judge))

    same = format_comparison(Comparison(configs=["a.toml", "a.toml"], runs=[run_a, run_a]))
    differ = format_comparison(Comparison(configs=["a.toml", "b.toml"], runs=[run_a, run_b]))

    assert (
        "Sampling: the model's defaults (reruns may differ) for the answers and the judge, "
        "on both sides." in same
    )
    assert (
        "Sampling for B: the model's defaults (reruns may differ) for the answers, "
        "temperature 0, seed 42 for the judge." in differ
    )


def test_failed_answer_is_recorded_and_the_run_goes_on() -> None:
    answers = {**ANSWERS, on("q1"): ModelRefusedError("Claude declined (cyber).")}

    result = evaluate(answers)

    q1 = outcome(result, "q1")
    assert q1.answer is None and q1.classification is None
    assert q1.error == "Claude declined (cyber)."
    assert outcome(result, "q8").error is not None
    assert result.summary.errors == 2
    assert len(result.questions) == 9


def test_judge_error_leaves_the_answer_unjudged_but_classified() -> None:
    judge = ScriptedChatModel({**VERDICTS, on("q7"): "not json"}, model="judge-model")

    result = evaluate(judge=judge)

    q7 = outcome(result, "q7")
    assert q7.judgement is None
    assert q7.judge_error is not None and "expected JSON" in q7.judge_error
    assert q7.classification is not None and q7.classification.failure is None
    assert result.summary.judge_errors == 1


def test_unavailable_provider_stops_the_run() -> None:
    answers = {**ANSWERS, on("q3"): ProviderUnavailableError("Ollama isn't running")}

    with pytest.raises(ProviderUnavailableError):
        evaluate(answers)


def test_first_stage_fetches_n_candidates_even_without_a_reranker() -> None:
    """So ranking_miss means the same thing with reranking on or off."""
    searcher = FakeSearcher()

    result = evaluate(searcher=searcher)

    assert set(searcher.requests) == {4}
    assert [c.chunk_id for c in outcome(result, "q2").retrieved] == ["x", "y"]
    assert outcome(result, "q2").candidate_ranks == {"c": 4}
    assert result.reranker is None


def test_reranker_chooses_the_chunks_the_model_sees() -> None:
    """With the order reversed, q2's labelled chunk c (#4) reaches the model."""
    pipeline = AnswerPipeline(
        mode="hybrid", k=2, candidates=4, indexing=IndexingSettings(), reranker=ReversingReranker()
    )

    result = evaluate(pipeline=pipeline)

    q2 = outcome(result, "q2")
    assert [(c.chunk_id, c.retrieval_rank) for c in q2.retrieved] == [("c", 4), ("z", 3)]
    assert q2.classification is not None
    assert q2.classification.failure == "false_abstain"
    assert result.reranker == "reversing-reranker"


class LoggingModel(ScriptedChatModel):
    """A scripted model that writes its name to a log shared with other models,
    so a test can see the order in which models were called and reset."""

    def __init__(self, log: list[str], replies: dict[str, str | Exception], model: str) -> None:
        super().__init__(replies, model=model)
        self.log = log

    def complete(self, system: str, user: str, schema: JsonSchema) -> ChatResponse:
        self.log.append(self.model)
        return super().complete(system, user, schema)

    def reset(self) -> None:
        self.log.append(f"reset {self.model}")


def test_every_question_is_answered_before_any_is_judged() -> None:
    """Two local models that don't fit on the GPU together are each loaded once per run,
    not swapped for every question, and both are unloaded before each pass."""
    log: list[str] = []
    answer_model = LoggingModel(log, ANSWERS, "answer-model")
    judge = LoggingModel(log, VERDICTS, "judge-model")

    evaluate_answers(DATASET, FakeSearcher(), PIPELINE, answer_model, judge)

    resets = ["reset answer-model", "reset judge-model"]
    answer_calls = len(DATASET.questions)  # q8's error still makes a call
    assert log[:2] == resets
    assert log[2 : 2 + answer_calls] == ["answer-model"] * answer_calls
    assert log[2 + answer_calls : 4 + answer_calls] == resets
    assert set(log[4 + answer_calls :]) == {"judge-model"}


def test_result_records_each_models_share_of_gpu_memory() -> None:
    """The GPU share is recorded per model, so a run that differs because Ollama split
    the model differently shows it (decision 016)."""
    answer_model = ScriptedChatModel(
        ANSWERS, model="answer-model", gpu=GpuPlacement(size_bytes=10**9, gpu_bytes=10**9)
    )
    judge = ScriptedChatModel(
        VERDICTS, model="judge-model", gpu=GpuPlacement(size_bytes=8 * 10**9, gpu_bytes=6 * 10**9)
    )

    result = evaluate_answers(DATASET, FakeSearcher(), PIPELINE, answer_model, judge)

    assert result.answer_model.gpu == answer_model.gpu
    assert result.judge.gpu == judge.gpu
    assert (
        "GPU memory: answers answer-model 1.0 of 1.0 GB (100%); "
        "judge judge-model 6.0 of 8.0 GB (75%)." in format_answers(result)
    )


def test_no_gpu_line_when_no_model_runs_locally() -> None:
    assert not any(line.startswith("GPU memory") for line in format_answers(evaluate()))


def test_comparison_warns_when_a_model_had_a_different_gpu_share_on_each_side() -> None:
    def run(judge_gpu_bytes: int) -> RunResult:
        judge = ScriptedChatModel(
            VERDICTS,
            model="judge-model",
            gpu=GpuPlacement(size_bytes=8 * 10**9, gpu_bytes=judge_gpu_bytes),
        )
        return RunResult(run=RUN_INFO, modes=[], answers=evaluate(judge=judge))

    same = format_comparison(Comparison(configs=["a", "b"], runs=[run(6 * 10**9), run(6 * 10**9)]))
    differ = format_comparison(
        Comparison(configs=["a", "b"], runs=[run(6 * 10**9), run(7 * 10**9)])
    )

    assert "A: GPU memory: judge judge-model 6.0 of 8.0 GB (75%)." in same
    assert not any("so a few of its replies may differ" in line for line in same)
    assert (
        "The judge judge-model had 75% of its memory on the GPU for A and 88% for B, "
        "so a few of its replies may differ for that reason alone." in differ
    )
    # A different GPU share doesn't make it a different judge.
    assert "Faithfulness judged by judge-model via ollama for both." in differ
    assert not any("The judges differ" in line for line in differ)


def test_progress_is_reported_after_each_question_in_each_pass() -> None:
    seen: list[tuple[str, int, int, str]] = []

    evaluate_answers(
        DATASET,
        FakeSearcher(),
        PIPELINE,
        ScriptedChatModel(ANSWERS),
        ScriptedChatModel(VERDICTS),
        on_progress=lambda stage, i, total, o: seen.append((stage, i, total, o.question_id)),
    )

    assert seen[0] == ("answer", 1, 9, "q1")
    assert seen[8] == ("answer", 9, 9, "q9")
    assert seen[9] == ("judge", 1, 9, "q1")
    assert seen[-1] == ("judge", 9, 9, "q9")
    assert len(seen) == 18


def test_summary_lists_failed_question_ids_by_type_and_unanswered_questions() -> None:
    """R9.1: the terminal summary names each failed question under its type."""
    lines = format_answers(evaluate())

    assert "Failures: 6 of 9 questions (2 passed, 1 not answered):" in lines
    assert "ranking_miss        1  q2" in lines
    assert "unsupported_claim   1  q7" in lines
    assert any(line.startswith("Not answered, q8: The model's reply wasn't") for line in lines)
    assert "Faithfulness judged by judge-model via ollama." in lines


def test_comparison_shows_each_side_and_b_minus_a() -> None:
    """R8.5: B answers q5 instead of wrongly abstaining, and every row shows the change.

    answered 4 -> 5; false_abstain 1 -> 0; passed 2 -> 3;
    faithfulness 0.875 -> (3.5 + 1) / 5 = 0.9; abstention precision 1/4 -> 1/3.
    """
    run_a = RunResult(run=RUN_INFO, modes=[], answers=evaluate())
    judge_b = ScriptedChatModel({**VERDICTS, on("q5"): verdicts(True)}, model="judge-model")
    answers_b = evaluate({**ANSWERS, on("q5"): answered("A [c:a].")}, judge=judge_b)
    run_b = RunResult(run=RUN_INFO, modes=[], answers=answers_b)

    lines = format_comparison(Comparison(configs=["a.toml", "b.toml"], runs=[run_a, run_b]))

    assert "  A  a.toml: answer-model via ollama (hybrid, k=2, not reranked)" in lines
    assert "Faithfulness judged by judge-model via ollama for both." in lines
    table = lines[next(i for i, line in enumerate(lines) if line.startswith("metric")) :]
    rows = {line.rsplit(maxsplit=3)[0].strip(): line.split()[-3:] for line in table}
    assert rows["answered"] == ["4", "5", "+1"]
    assert rows["false_abstain"] == ["1", "0", "-1"]
    assert rows["passed"] == ["2", "3", "+1"]
    assert rows["faithfulness"] == ["0.875", "0.900", "+0.025"]
    assert rows["abstention precision"] == ["0.250", "0.333", "+0.083"]
    assert rows["cost (USD)"] == ["0.0000", "0.0000", "+0.0000"]
