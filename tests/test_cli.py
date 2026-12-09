"""Tests for the command-line interface (R4.4, R7.4, R8, R9.1, R10, N5)."""

import json
from pathlib import Path

import pytest
from fakes import FakeChatModel, FakeEmbedder, FakeReranker, ScriptedChatModel
from typer.testing import CliRunner, Result

from rag_eval_lab import __version__, cli, loading
from rag_eval_lab.cli import app
from rag_eval_lab.config import ChunkingSettings, Sampling, Settings, load_settings
from rag_eval_lab.dataset import (
    DatasetMeta,
    EvalQuestion,
    label_for,
    load_dataset,
    meta_path_for,
    save_questions,
)
from rag_eval_lab.ingest import CHUNKS_FILENAME, load_chunks

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI never loads a real model in tests."""
    monkeypatch.setattr(
        loading, "create_embedder", lambda settings, device: FakeEmbedder(settings.model)
    )


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "rag.toml"
    path.write_text(
        f'[paths]\nindex_dir = "{(tmp_path / "index").as_posix()}"\n'
        '[compute]\ndevice = "cpu"\n'
        "[chunking]\nchunk_size = 200\nchunk_overlap = 20\n"
        '[embedding]\nmodel = "fake-model"\n'
        f'[eval]\nruns_dir = "{(tmp_path / "runs").as_posix()}"\n',
        encoding="utf-8",
    )
    return path


def test_version_prints_package_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_ingest_produces_deterministic_chunks(
    docs_dir: Path, tmp_path: Path, config_path: Path
) -> None:
    """M1 acceptance check (R1.3, R2.3): `ingest` writes chunks, a re-run skips every
    file, and a fresh ingest elsewhere produces byte-identical chunks."""
    first = runner.invoke(app, ["ingest", str(docs_dir), "--config", str(config_path)])
    assert first.exit_code == 0, first.output
    assert "added      4" in first.stdout

    rerun = runner.invoke(app, ["ingest", str(docs_dir), "--config", str(config_path)])
    assert rerun.exit_code == 0, rerun.output
    assert "unchanged  4" in rerun.stdout

    fresh_index = tmp_path / "fresh-index"
    fresh = runner.invoke(
        app,
        ["ingest", str(docs_dir), "--config", str(config_path), "--index-dir", str(fresh_index)],
    )
    assert fresh.exit_code == 0, fresh.output

    original_chunks = (tmp_path / "index" / CHUNKS_FILENAME).read_bytes()
    assert original_chunks
    assert (fresh_index / CHUNKS_FILENAME).read_bytes() == original_chunks


def test_cli_flags_override_config(docs_dir: Path, tmp_path: Path, config_path: Path) -> None:
    """N2: CLI flags take precedence over rag.toml."""
    result = runner.invoke(
        app,
        [
            "ingest",
            str(docs_dir),
            "--config",
            str(config_path),
            "--chunk-size",
            "50",
            "--chunk-overlap",
            "10",
        ],
    )

    assert result.exit_code == 0, result.output
    assert max(len(chunk.text) for chunk in load_chunks(tmp_path / "index")) <= 50


def test_verbose_logs_stage_timings(docs_dir: Path, config_path: Path) -> None:
    """N5: --verbose shows each stage's timing."""
    result = runner.invoke(
        app, ["ingest", str(docs_dir), "--config", str(config_path), "--verbose"]
    )

    assert result.exit_code == 0, result.output
    for stage in ("discover_files", "load_and_chunk", "embed_chunks", "save_index", "ingest"):
        assert f"stage={stage} duration_ms=" in result.stderr


def test_without_verbose_no_debug_logs(docs_dir: Path, config_path: Path) -> None:
    result = runner.invoke(app, ["ingest", str(docs_dir), "--config", str(config_path)])

    assert "stage=" not in result.stderr


def test_unreadable_file_exits_with_error(docs_dir: Path, config_path: Path) -> None:
    (docs_dir / "broken.txt").write_bytes(b"\xff\xfe")

    result = runner.invoke(app, ["ingest", str(docs_dir), "--config", str(config_path)])

    assert result.exit_code == 1
    assert "failed     1" in result.stdout
    assert "broken.txt" in result.stderr


def test_missing_directory_exits_with_error(tmp_path: Path, config_path: Path) -> None:
    result = runner.invoke(app, ["ingest", str(tmp_path / "nope"), "--config", str(config_path)])

    assert result.exit_code == 1
    assert "Not a directory" in result.stderr


def test_invalid_config_exits_with_error(docs_dir: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["ingest", str(docs_dir), "--config", str(tmp_path / "missing.toml")]
    )

    assert result.exit_code == 1
    assert "Config file not found" in result.stderr


@pytest.fixture
def ingested(docs_dir: Path, config_path: Path) -> Path:
    """The config path, after ingesting the fixture documents with it."""
    result = runner.invoke(app, ["ingest", str(docs_dir), "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    return config_path


def ask(config_path: Path, *args: str) -> Result:
    """`ask` showing only what was retrieved, as it did before answers were generated."""
    return runner.invoke(app, ["ask", *args, "--retrieve-only", "--config", str(config_path)])


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_ask_explain_shows_ranked_chunks_for_every_mode(ingested: Path, mode: str) -> None:
    """M2 acceptance check (R4.1-R4.4): `ask --explain` shows ranked chunks with
    scores in each retrieval mode."""
    result = ask(ingested, "delete a widget", "--mode", mode, "-k", "3", "--explain")

    assert result.exit_code == 0, result.output
    assert f"({mode})" in result.stdout
    assert "1. [reference/api.html#" in result.stdout
    assert "score=" in result.stdout
    assert "   > " in result.stdout  # full chunk text
    assert "\n4. [" not in result.stdout


def test_hybrid_explain_shows_each_retrievers_rank(ingested: Path) -> None:
    """R4.3: the fused ranking is explained by the rank each retriever gave."""
    result = ask(ingested, "delete a widget", "--mode", "hybrid", "--explain")

    assert "vector #" in result.stdout
    assert "bm25 #" in result.stdout


def test_ask_without_explain_shows_snippets_not_scores(ingested: Path) -> None:
    result = ask(ingested, "delete a widget", "-k", "2")

    assert result.exit_code == 0, result.output
    assert "score=" not in result.stdout
    assert "Deletes a widget." in result.stdout


def test_mode_and_k_come_from_config_unless_overridden(ingested: Path) -> None:
    """R4.4: mode and k come from rag.toml, and CLI flags override them."""
    from_config = ask(ingested, "widget")
    overridden = ask(ingested, "widget", "--mode", "bm25", "-k", "2")

    assert "(vector)" in from_config.stdout
    assert from_config.stdout.count("\n1. [") == 1
    assert "\n5. [" in from_config.stdout  # retrieval.k defaults to 5
    assert "(bm25)" in overridden.stdout
    assert "\n2. [" in overridden.stdout
    assert "\n3. [" not in overridden.stdout


def test_bm25_with_no_matching_words_says_so(ingested: Path) -> None:
    result = ask(ingested, "zebra", "--mode", "bm25")

    assert result.exit_code == 0, result.output
    assert "No matching chunks." in result.stdout


def test_ask_before_ingest_explains_what_to_do(config_path: Path) -> None:
    result = ask(config_path, "anything")

    assert result.exit_code == 1
    assert "Run `rag ingest <dir>` first" in result.stderr


def test_unknown_mode_is_rejected(ingested: Path) -> None:
    result = ask(ingested, "widget", "--mode", "fuzzy")

    assert result.exit_code != 0


def test_k_above_hybrid_candidates_is_a_config_error(ingested: Path) -> None:
    result = ask(ingested, "widget", "-k", "500")

    assert result.exit_code == 1
    assert "hybrid_candidates" in result.stderr


def write_fixture_dataset(config_path: Path, chunk_size: int = 200) -> Path:
    """A one-question dataset labelling the first chunk of the ingested fixtures."""
    chunks = load_chunks(config_path.parent / "index")
    path = config_path.parent / "fixture-v1.jsonl"
    question = EvalQuestion(
        id="q1",
        question="What are widgets?",
        type="factual",
        relevant_chunks=[label_for(chunks[0])],
        reference_answer="Small, reusable parts.",
    )
    save_questions(path, [question])
    meta = DatasetMeta(
        name="fixture",
        version=1,
        corpus="fixtures",
        corpus_dir="tests/fixtures/docs",
        chunking=ChunkingSettings(chunk_size=chunk_size, chunk_overlap=20),
    )
    meta_path_for(path).write_text(meta.model_dump_json())
    return path


def test_review_checks_a_question_and_reports_progress(ingested: Path) -> None:
    """R7.4: `rag review` shows each unchecked question and saves the decision."""
    path = write_fixture_dataset(ingested)

    result = runner.invoke(
        app, ["review", "--config", str(ingested), "--dataset", str(path)], input="a\n"
    )

    assert result.exit_code == 0, result.output
    assert "Q: What are widgets?" in result.stdout
    assert "Checked by hand: 1 of 1" in result.stdout
    assert load_dataset(path).questions[0].checked


def test_review_with_everything_checked_says_so(ingested: Path) -> None:
    path = write_fixture_dataset(ingested)
    runner.invoke(app, ["review", "--config", str(ingested), "--dataset", str(path)], input="a\n")

    result = runner.invoke(app, ["review", "--config", str(ingested), "--dataset", str(path)])

    assert "All 1 questions are already checked." in result.stdout


def test_review_refuses_labels_made_with_other_chunk_settings(ingested: Path) -> None:
    path = write_fixture_dataset(ingested, chunk_size=500)

    result = runner.invoke(app, ["review", "--config", str(ingested), "--dataset", str(path)])

    assert result.exit_code == 1
    assert "labelled with chunk settings" in result.stderr


def run_eval(config_path: Path, *args: str) -> Result:
    """`eval` on the fixture dataset, measuring retrieval only (no model is called)."""
    return eval_with_answers(config_path, "--retrieval-only", *args)


def eval_with_answers(config_path: Path, *args: str) -> Result:
    dataset = write_fixture_dataset(config_path)
    return runner.invoke(
        app, ["eval", "--config", str(config_path), "--dataset", str(dataset), *args]
    )


def test_eval_prints_metrics_for_each_mode_and_saves_a_run(ingested: Path) -> None:
    """M3 acceptance check (R8.1, R8.4): `eval` prints recall@k, MRR and nDCG@10 for
    every retrieval mode and writes a results file."""
    result = run_eval(ingested)

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    header = next(line for line in lines if line.startswith("mode"))
    for column in ("recall@1", "recall@3", "recall@5", "recall@10", "MRR", "nDCG@10"):
        assert column in header
    for mode in ("vector", "bm25", "hybrid"):
        assert any(line.startswith(f"{mode} ") for line in lines)
    run_files = list((ingested.parent / "runs").glob("*.json"))
    assert len(run_files) == 1
    assert f"Saved {run_files[0]}" in result.stdout


def test_eval_warns_while_labels_are_unchecked(ingested: Path) -> None:
    """R7.4: results are flagged as provisional until every label is checked by hand."""
    result = run_eval(ingested)

    assert "Labels checked by hand: 0/1." in result.stdout
    assert "provisional" in result.stdout


def test_eval_modes_can_be_chosen_on_the_command_line(ingested: Path) -> None:
    result = run_eval(ingested, "--mode", "bm25")

    assert result.exit_code == 0, result.output
    assert any(line.startswith("bm25 ") for line in result.stdout.splitlines())
    assert not any(line.startswith("vector ") for line in result.stdout.splitlines())


def test_eval_rejects_an_unknown_mode(ingested: Path) -> None:
    result = run_eval(ingested, "--mode", "fuzzy")

    assert result.exit_code == 1
    assert "Invalid settings" in result.stderr


def test_eval_refuses_stale_labels(ingested: Path) -> None:
    """R7.5: labels made with other chunk settings are refused, not silently scored."""
    dataset = write_fixture_dataset(ingested, chunk_size=500)

    result = runner.invoke(
        app, ["eval", "--config", str(ingested), "--dataset", str(dataset), "--retrieval-only"]
    )

    assert result.exit_code == 1
    assert "labelled with chunk settings" in result.stderr


RERANK_SECTION = '[rerank]\nenabled = true\nmodel = "fake-reranker"\ncandidates = 10\n'


@pytest.fixture
def fake_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loading, "create_reranker", lambda settings, device: FakeReranker())


@pytest.fixture
def reranking(ingested: Path, fake_reranker: None) -> Path:
    """The ingested config, with reranking enabled."""
    ingested.write_text(ingested.read_text() + RERANK_SECTION, encoding="utf-8")
    return ingested


def test_ask_reranks_when_enabled_and_explains_both_ranks(reranking: Path) -> None:
    """R5.1: reranked hits show the reranker's score and their first-stage rank."""
    result = ask(reranking, "delete a widget", "-k", "3", "--explain")

    assert result.exit_code == 0, result.output
    assert "(vector, reranked by fake-reranker)" in result.stdout
    assert "rerank=" in result.stdout
    assert "was vector #" in result.stdout


def test_ask_no_rerank_switches_it_off(reranking: Path) -> None:
    """R5.2: reranking can be switched off from the command line."""
    result = ask(reranking, "delete a widget", "--no-rerank", "--explain")

    assert result.exit_code == 0, result.output
    assert "reranked by" not in result.stdout
    assert "rerank=" not in result.stdout


def test_ask_rerank_switches_it_on(ingested: Path, fake_reranker: None) -> None:
    ingested.write_text(
        ingested.read_text() + RERANK_SECTION.replace("enabled = true", "enabled = false"),
        encoding="utf-8",
    )

    result = ask(ingested, "delete a widget", "--rerank")

    assert "reranked by fake-reranker" in result.stdout


def test_ask_rerank_without_a_model_is_a_clear_error(ingested: Path) -> None:
    result = ask(ingested, "delete a widget", "--rerank")

    assert result.exit_code == 1
    assert "no rerank.model" in result.stderr


def test_eval_compares_each_mode_with_and_without_reranking(reranking: Path) -> None:
    """M4 acceptance check (R5.2, R8.1): `eval` shows a with/without reranking comparison."""
    result = run_eval(reranking)

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    for mode in ("vector", "bm25", "hybrid"):
        assert any(line.startswith(f"{mode} ") for line in lines)
        assert any(line.startswith(f"{mode}+rerank ") for line in lines)
    assert "Effect of reranking the top 10 candidates with fake-reranker:" in result.stdout
    assert "reranker on cpu" in result.stdout


def test_eval_no_rerank_skips_the_comparison(reranking: Path) -> None:
    result = run_eval(reranking, "--no-rerank")

    assert result.exit_code == 0, result.output
    assert "+rerank" not in result.stdout
    assert "Effect of reranking" not in result.stdout


def test_eval_rerank_without_a_model_is_a_clear_error(ingested: Path) -> None:
    result = run_eval(ingested, "--rerank")

    assert result.exit_code == 1
    assert "no rerank.model" in result.stderr


GENERATION_SECTIONS = (
    '[generation]\nprovider = "ollama"\n[ollama]\nmodel = "local-model"\n'
    '[anthropic]\nmodel = "claude-model"\n'
)


@pytest.fixture
def answering(ingested: Path) -> Path:
    """The ingested config, with both providers configured."""
    ingested.write_text(ingested.read_text() + GENERATION_SECTIONS, encoding="utf-8")
    return ingested


def fake_model(monkeypatch: pytest.MonkeyPatch, reply: str) -> list[Settings]:
    """Make `ask` use a FakeChatModel; returns the settings each model was created with."""
    created: list[Settings] = []

    def create(settings: Settings, sampling: Sampling | None = None) -> FakeChatModel:
        created.append(settings)
        return FakeChatModel(reply, sampling)

    monkeypatch.setattr(cli, "create_chat_model", create)
    return created


def model_of(settings: Settings) -> str:
    section = settings.ollama if settings.generation.provider == "ollama" else settings.anthropic
    assert section is not None
    return section.model


def answer(config_path: Path, *args: str) -> Result:
    return runner.invoke(app, ["ask", *args, "--config", str(config_path)])


def first_chunk_id(config_path: Path) -> str:
    return load_chunks(config_path.parent / "index")[0].id


def test_ask_prints_a_cited_answer_with_its_sources(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5 acceptance check (R6.1, R10): `ask` answers with inline citations and lists
    the cited chunks with their headings and what the call cost."""
    chunks = load_chunks(answering.parent / "index")
    reply = json.dumps(
        {"status": "answered", "answer": f"Widgets are small parts [c:{chunks[0].id}]."}
    )
    fake_model(monkeypatch, reply)

    result = answer(answering, "What are widgets?", "--mode", "bm25", "-k", "10")

    assert result.exit_code == 0, result.output
    assert f"Widgets are small parts [c:{chunks[0].id}]." in result.stdout
    assert "Sources:" in result.stdout
    assert f"  [c:{chunks[0].id}] {' > '.join(chunks[0].heading_path)}" in result.stdout
    assert "fake-chat-model via ollama" in result.stdout
    assert "$0.0000" in result.stdout
    assert "Warning" not in result.stdout


def test_ask_abstains_explicitly(answering: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """M5 acceptance check (R6.2): an unanswerable question gets "not found", not a guess."""
    reply = json.dumps({"status": "not_found", "answer": "The documents don't cover pricing."})
    fake_model(monkeypatch, reply)

    result = answer(answering, "How much do widgets cost?")

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("Not found in the documents.\n")
    assert "The documents don't cover pricing." in result.stdout
    assert "Sources:" not in result.stdout


def test_ask_flags_a_citation_of_a_chunk_it_was_never_given(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6.3: an invalid citation stays in the answer and is called out."""
    reply = json.dumps({"status": "answered", "answer": "Widgets [c:made-up.md#9]."})
    fake_model(monkeypatch, reply)

    result = answer(answering, "What are widgets?")

    assert result.exit_code == 0, result.output
    assert "Widgets [c:made-up.md#9]." in result.stdout
    assert "Warning: the answer cites made-up.md#9, which it was never given." in result.stdout


def test_ask_flags_an_answer_without_citations(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model(monkeypatch, json.dumps({"status": "answered", "answer": "Widgets."}))

    result = answer(answering, "What are widgets?")

    assert "Warning: the answer cites no chunks" in result.stdout


def test_ask_json_prints_the_full_answer_record(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6.4: the record holds the provider, model, tokens, latency and chunks seen."""
    chunk_id = first_chunk_id(answering)
    reply = json.dumps({"status": "answered", "answer": f"Widgets [c:{chunk_id}]."})
    fake_model(monkeypatch, reply)

    result = answer(answering, "What are widgets?", "--json", "-k", "3")

    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)
    assert record["status"] == "answered"
    assert record["call"]["provider"] == "ollama"
    assert record["call"]["model"] == "fake-chat-model"
    assert record["call"]["input_tokens"] > 0
    assert record["call"]["latency_ms"] == 12.5
    assert len(record["chunks"]) == 3
    assert record["retrieval"] == {"mode": "vector", "k": 3, "reranker": None}


def test_ask_explain_shows_the_chunks_then_the_answer(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model(monkeypatch, json.dumps({"status": "not_found", "answer": "Nothing."}))

    result = answer(answering, "What are widgets?", "--explain")

    assert result.exit_code == 0, result.output
    assert result.stdout.index("score=") < result.stdout.index("Not found in the documents.")


def test_provider_and_model_flags_override_the_config(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R10, R11.2: --provider switches provider (and its model); --model overrides that model."""
    created = fake_model(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))

    answer(answering, "q")
    answer(answering, "q", "--provider", "anthropic")
    answer(answering, "q", "--provider", "anthropic", "--model", "claude-other")
    answer(answering, "q", "--model", "local-other")

    assert [(s.generation.provider, model_of(s)) for s in created] == [
        ("ollama", "local-model"),
        ("anthropic", "claude-model"),
        ("anthropic", "claude-other"),
        ("ollama", "local-other"),
    ]


def test_ask_without_an_api_key_explains_what_to_do(
    answering: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11.5: choosing Claude with no ANTHROPIC_API_KEY gives a clear error up front."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    result = answer(answering, "What are widgets?", "--provider", "anthropic")

    assert result.exit_code == 1
    assert "Error: ANTHROPIC_API_KEY isn't set." in result.stderr
    assert "--provider ollama" in result.stderr
    assert "Traceback" not in result.output


def test_ask_with_no_provider_configured_is_a_clear_error(ingested: Path) -> None:
    result = answer(ingested, "What are widgets?")

    assert result.exit_code == 1
    assert "no [ollama] section" in result.stderr


def test_ask_retrieve_only_calls_no_model(ingested: Path) -> None:
    """Retrieval alone still works with no provider configured."""
    result = ask(ingested, "delete a widget", "-k", "2")

    assert result.exit_code == 0, result.output
    assert "Top 2 of k=2 chunks" in result.stdout


# --- Evaluating answers (R8.2, R8.3, R9.1, R10, R11.4) -------------------------

JUDGE_SECTION = '[judge]\nprovider = "ollama"\nmodel = "judge-model"\n'


@pytest.fixture
def evaluating(answering: Path) -> Path:
    """The answering config, with a judge configured."""
    answering.write_text(answering.read_text() + JUDGE_SECTION, encoding="utf-8")
    return answering


def fake_eval_models(
    monkeypatch: pytest.MonkeyPatch, answer_reply: str, judge_model: str | None = None
) -> list[Settings]:
    """Fake the answer model and the judge (named `judge_model`, or as configured).
    Returns the settings each answer model was made with."""
    created = fake_model(monkeypatch, answer_reply)
    verdict = json.dumps({"claims": [{"claim": "c", "reason": "r", "supported": True}]})

    def create_judge(settings: Settings, sampling: Sampling | None = None) -> ScriptedChatModel:
        assert settings.judge is not None
        return ScriptedChatModel(
            {"Question:": verdict}, model=judge_model or settings.judge.model, sampling=sampling
        )

    monkeypatch.setattr(cli, "create_judge_model", create_judge)
    return created


def test_eval_answers_judges_and_classifies_every_question(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M6 (R8.2, R9.1, R11.4): `eval` reports answer metrics, failures by type and the
    judge, and saves every answer with its judgement and failure type."""
    chunk_id = first_chunk_id(evaluating)
    fake_eval_models(
        monkeypatch, json.dumps({"status": "answered", "answer": f"Widgets [c:{chunk_id}]."})
    )

    result = eval_with_answers(evaluating)

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert (
        "Answers from fake-chat-model via ollama (vector, k=5, not reranked), 1 questions:" in out
    )
    assert "Faithfulness judged by judge-model via ollama." in out
    assert "citation validity     1.000" in out
    assert "faithfulness          1.000" in out
    assert "abstention precision    n/a" in out
    assert "Failures: 0 of 1 questions (1 passed):" in out
    for failure in ("retrieval_miss", "ranking_miss", "unsupported_claim"):
        assert any(line.startswith(f"{failure} ") for line in out.splitlines())
    assert "Cost: $0.0000" in out
    assert "answer [1/1] q1 answered" in result.stderr
    assert "judge [1/1] q1 passed" in result.stderr
    [run_file] = (evaluating.parent / "runs").glob("*.json")
    saved = json.loads(run_file.read_text())
    assert saved["answers"]["judge"]["model"] == "judge-model"
    question = saved["answers"]["questions"][0]
    assert question["classification"]["failure"] is None
    assert question["judgement"]["faithfulness"] == 1.0


def test_eval_names_the_failure_type_of_each_failed_question(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9.1: an answerable question the model gave up on, with the answer in front of it."""
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "Not covered."}))

    result = eval_with_answers(evaluating)

    assert result.exit_code == 0, result.output
    assert "Failures: 1 of 1 questions (0 passed):" in result.stdout
    assert any(
        line.split()[:3] == ["false_abstain", "1", "q1"] for line in result.stdout.splitlines()
    )
    assert "answer [1/1] q1 not found" in result.stderr
    assert "judge [1/1] q1 false_abstain" in result.stderr


def test_eval_warns_when_the_judge_also_wrote_the_answers(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11.4: a judge grading its own answers is called out."""
    fake_eval_models(
        monkeypatch,
        json.dumps({"status": "not_found", "answer": "-"}),
        judge_model="fake-chat-model",
    )

    result = eval_with_answers(evaluating)

    assert "It also wrote the answers, so it may judge them too kindly." in result.stdout


def test_eval_answers_and_judges_with_the_configured_temperature_and_seed(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8.4: eval passes [eval.sampling] to both models, says so, and saves it with the run."""
    evaluating.write_text(
        evaluating.read_text() + "[eval.sampling]\ntemperature = 0.0\nseed = 42\n",
        encoding="utf-8",
    )
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))

    result = eval_with_answers(evaluating)

    assert result.exit_code == 0, result.output
    assert "Sampling: temperature 0, seed 42 for the answers and the judge." in result.stdout
    [run_file] = (evaluating.parent / "runs").glob("*.json")
    saved = json.loads(run_file.read_text())["answers"]
    assert saved["answer_model"]["sampling"] == {"temperature": 0.0, "seed": 42}
    assert saved["judge"]["sampling"] == {"temperature": 0.0, "seed": 42}


def test_eval_says_when_the_models_sample_with_their_defaults(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))

    result = eval_with_answers(evaluating)

    assert (
        "Sampling: the model's defaults (reruns may differ) for the answers and the judge."
        in result.stdout
    )


def test_eval_provider_and_model_flags_override_the_answer_model(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R10: `eval` accepts --provider and --model like `ask`."""
    created = fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))

    eval_with_answers(evaluating, "--model", "local-other")
    eval_with_answers(evaluating, "--provider", "anthropic")

    assert [(s.generation.provider, model_of(s)) for s in created] == [
        ("ollama", "local-other"),
        ("anthropic", "claude-model"),
    ]


def test_eval_without_a_judge_is_a_clear_error(answering: Path) -> None:
    result = eval_with_answers(answering)

    assert result.exit_code == 1
    assert "no [judge] section" in result.stderr


def test_eval_without_an_api_key_explains_what_to_do(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11.5: reported before any retrieval work starts."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    result = eval_with_answers(evaluating, "--provider", "anthropic")

    assert result.exit_code == 1
    assert "Error: ANTHROPIC_API_KEY isn't set." in result.stderr


def test_eval_retrieval_only_needs_no_model(ingested: Path) -> None:
    result = run_eval(ingested)

    assert result.exit_code == 0, result.output
    assert "Answers from" not in result.stdout
    [run_file] = (ingested.parent / "runs").glob("*.json")
    assert json.loads(run_file.read_text())["answers"] is None


# --- Comparing two configurations (R8.5) ----------------------------------------


def write_variant(base: Path, name: str, text: str) -> Path:
    """A config file that extends `base` and changes a few settings."""
    path = base.parent / name
    path.write_text(f'extends = "{base.name}"\n{text}', encoding="utf-8")
    return path


def compare(config_a: Path, config_b: Path, *args: str) -> Result:
    dataset = write_fixture_dataset(config_a)
    return runner.invoke(
        app,
        ["eval", "--compare", str(config_a), str(config_b), "--dataset", str(dataset), *args],
    )


def comparison_row(output: str, metric: str) -> list[str]:
    """The A, B and B-A cells of a metric's row in the comparison table."""
    line = next(line for line in output.splitlines() if line.strip().startswith(f"{metric} "))
    return line.split()[-3:]


def test_compare_reports_two_configurations_side_by_side(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M6 acceptance check (R8.5): the same questions under two configurations, with
    every metric and failure count side by side, saved as one results file."""
    created = fake_eval_models(
        monkeypatch, json.dumps({"status": "not_found", "answer": "Not covered."})
    )
    variant = write_variant(evaluating, "k2.toml", "[retrieval]\nk = 2\n")

    result = compare(evaluating, variant)

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert "the same 1 questions for both:" in out
    assert f"  A  {evaluating}: fake-chat-model via ollama (vector, k=5, not reranked)" in out
    assert f"  B  {variant}: fake-chat-model via ollama (vector, k=2, not reranked)" in out
    assert "Faithfulness judged by judge-model via ollama for both." in out
    assert comparison_row(out, "metric") == ["A", "B", "B-A"]
    assert comparison_row(out, "said not found") == ["1", "1", "+0"]
    assert comparison_row(out, "false_abstain") == ["1", "1", "+0"]
    for metric in ("recall@1", "MRR", "nDCG@10", "faithfulness", "cost (USD)"):
        assert len(comparison_row(out, metric)) == 3
    assert [s.retrieval.k for s in created] == [5, 2]
    [saved_file] = (evaluating.parent / "runs").glob("*_compare.json")
    saved = json.loads(saved_file.read_text())
    assert saved["configs"] == [str(evaluating), str(variant)]
    assert [run["answers"]["k"] for run in saved["runs"]] == [5, 2]
    assert f"Saved {saved_file}" in out


def test_compare_runs_both_on_the_same_questions(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8.5: B's own eval.dataset is ignored, so both sides answer the same questions."""
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))
    variant = write_variant(evaluating, "other.toml", '[eval]\ndataset = "elsewhere.jsonl"\n')

    result = compare(evaluating, variant)

    assert result.exit_code == 0, result.output
    [saved_file] = (evaluating.parent / "runs").glob("*_compare.json")
    datasets = [run["run"]["dataset"] for run in json.loads(saved_file.read_text())["runs"]]
    assert datasets[0] == datasets[1]


def test_compare_warns_when_the_judges_differ(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11.4: scores from two different judges aren't directly comparable."""
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))
    variant = write_variant(evaluating, "judge.toml", '[judge]\nmodel = "other-judge"\n')

    result = compare(evaluating, variant)

    assert "judge-model via ollama for A and other-judge via ollama for B" in result.stdout
    assert "aren't directly comparable" in result.stdout


def test_compare_checks_both_configurations_before_running_either(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R11.5: a missing key for B stops the command before A's slow run, not after it."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    variant = write_variant(evaluating, "claude.toml", '[generation]\nprovider = "anthropic"\n')

    result = compare(evaluating, variant)

    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY isn't set" in result.stderr
    assert "Answering" not in result.stderr


def test_compare_refuses_flags_that_would_change_one_configuration(evaluating: Path) -> None:
    result = compare(evaluating, evaluating, "--model", "x", "--no-rerank")

    assert result.exit_code == 1
    assert "can't be combined with --rerank/--no-rerank, --model" in result.stderr


def test_repository_claude_variant_switches_only_the_answer_provider() -> None:
    """configs/claude.toml answers with Claude and keeps rag.toml's judge, so a
    comparison with rag.toml is scored by the same judge."""
    base = load_settings(REPO_ROOT / "rag.toml")
    claude = load_settings(REPO_ROOT / "configs" / "claude.toml")

    assert claude.generation.provider == "anthropic"
    assert claude.judge == base.judge
    assert claude.model_dump(exclude={"generation"}) == base.model_dump(exclude={"generation"})


def test_report_builds_a_page_from_an_eval_run(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M7 acceptance check (R9.2): `report` builds the HTML page from a results file."""
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "Not covered."}))
    eval_with_answers(evaluating)
    [run_file] = (evaluating.parent / "runs").glob("*.json")

    result = runner.invoke(app, ["report", str(run_file)])

    assert result.exit_code == 0, result.output
    page = run_file.with_suffix(".html")
    assert f"Wrote {page}" in result.stdout
    html = page.read_text(encoding="utf-8")
    assert '<article class="card" id="run-q1">' in html  # q1 was a false abstain
    assert "false_abstain" in html


def test_report_writes_where_output_says(
    evaluating: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_eval_models(monkeypatch, json.dumps({"status": "not_found", "answer": "-"}))
    eval_with_answers(evaluating)
    [run_file] = (evaluating.parent / "runs").glob("*.json")
    target = tmp_path / "pages" / "report.html"
    target.parent.mkdir()

    result = runner.invoke(app, ["report", str(run_file), "--output", str(target)])

    assert result.exit_code == 0, result.output
    assert target.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_report_on_a_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", str(tmp_path / "nope.json")])

    assert result.exit_code == 1
    assert "Results file not found" in result.stderr
