"""Command-line interface, exposed as the `rag` command (R10)."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from rag_eval_lab import __version__
from rag_eval_lab.answer_evaluation import (
    AnswerPipeline,
    Pass,
    QuestionOutcome,
    evaluate_answers,
)
from rag_eval_lab.answering import NOT_FOUND_TEXT, Answer, AnswerError, answer_question
from rag_eval_lab.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    ProviderName,
    RetrievalMode,
    Settings,
    load_settings,
)
from rag_eval_lab.dataset import DatasetError, check_against_index, load_dataset
from rag_eval_lab.devices import DeviceError, release_cached_gpu_memory
from rag_eval_lab.embedding import EmbeddingError
from rag_eval_lab.evaluation import RerankStage, evaluate_retrieval
from rag_eval_lab.files import write_atomically
from rag_eval_lab.indexing import HEADING_SEPARATOR
from rag_eval_lab.ingest import IngestError, ingest_directory, load_chunks
from rag_eval_lab.loaders import normalize_whitespace
from rag_eval_lab.loading import ModelLoader
from rag_eval_lab.log import configure_logging, timed
from rag_eval_lab.models import Chunk
from rag_eval_lab.providers import create_chat_model, create_judge_model
from rag_eval_lab.providers.base import ChatModel, ProviderError
from rag_eval_lab.report import ReportError, load_results, render_report
from rag_eval_lab.reranking import RerankError
from rag_eval_lab.reranking import retrieve as retrieve_with_rerank
from rag_eval_lab.retrieval import Hit, RetrievalError, RetrievalResult, SearchIndex
from rag_eval_lab.review import review_dataset
from rag_eval_lab.runs import Comparison, RunResult, describe_run, save_comparison, save_run
from rag_eval_lab.summary import format_answers, format_comparison, format_run
from rag_eval_lab.vector_store import VectorIndexError

app = typer.Typer(
    help="Answer questions over documents with citations, and measure how well it works.",
    no_args_is_help=True,
)

ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="Path to the TOML configuration file.")
]
VerboseOption = Annotated[
    bool, typer.Option("--verbose", "-v", help="Log each stage and how long it took.")
]


def _print_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_print_version, is_eager=True, help="Print the version and exit."
        ),
    ] = False,
) -> None:
    """rag-eval-lab command-line interface."""


@app.command()
def ingest(
    source_dir: Annotated[
        Path, typer.Argument(help="Directory of .md, .txt, .html and .pdf files to ingest.")
    ],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    index_dir: Annotated[
        Path | None, typer.Option(help="Where to write chunks. Overrides paths.index_dir.")
    ] = None,
    chunk_size: Annotated[
        int | None, typer.Option(help="Maximum chunk length in characters.")
    ] = None,
    chunk_overlap: Annotated[
        int | None, typer.Option(help="Overlap, in characters, when a paragraph is split.")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Load, chunk, embed and save documents. Unchanged files and chunks are skipped."""
    configure_logging(verbose)
    settings = _load_settings_or_exit(
        config,
        {
            "paths": {"index_dir": index_dir},
            "chunking": {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
        },
    )
    models = ModelLoader(settings)
    try:
        with timed("ingest"):
            report = ingest_directory(source_dir, settings, models.embedder)
    except (IngestError, EmbeddingError, DeviceError) as error:
        _exit_with_error(str(error))

    typer.echo(f"Ingested {source_dir} into {settings.paths.index_dir}")
    for label, count in (
        ("added", len(report.added)),
        ("updated", len(report.updated)),
        ("unchanged", len(report.unchanged)),
        ("removed", len(report.removed)),
        ("failed", len(report.failed)),
        ("chunks", report.chunk_count),
        ("embedded", report.embedded_count),
    ):
        typer.echo(f"  {label:<10} {count}")
    for model, device in models.devices().items():
        typer.echo(f"  {model} ran on {device}")
    if report.failed:
        _exit_with_error(f"{len(report.failed)} file(s) could not be read; see the warnings above.")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer from the documents.")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    mode: Annotated[
        RetrievalMode | None,
        typer.Option(help="vector, bm25 or hybrid. Overrides retrieval.mode."),
    ] = None,
    k: Annotated[
        int | None, typer.Option("-k", help="How many chunks to use. Overrides retrieval.k.")
    ] = None,
    explain: Annotated[
        bool,
        typer.Option("--explain", help="Also show the retrieved chunks, with scores and ranks."),
    ] = False,
    rerank: Annotated[
        bool | None,
        typer.Option(
            "--rerank/--no-rerank", help="Rerank the candidates. Overrides rerank.enabled."
        ),
    ] = None,
    provider: Annotated[
        ProviderName | None,
        typer.Option(help="anthropic or ollama. Overrides generation.provider."),
    ] = None,
    model: Annotated[
        str | None, typer.Option(help="Model name. Overrides the provider's configured model.")
    ] = None,
    retrieve_only: Annotated[
        bool,
        typer.Option("--retrieve-only", help="Only show the retrieved chunks; no model is called."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the full answer record as JSON (R6.4)."),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Answer a question from the documents, citing the chunks it used (R6, R10).

    If the documents don't contain the answer, says so instead of guessing.
    """
    configure_logging(verbose)
    overrides: dict[str, dict[str, Any]] = {
        "retrieval": {"mode": mode, "k": k},
        "rerank": {"enabled": rerank},
        "generation": {"provider": provider},
    }
    settings = _load_settings_with_model(config, overrides, model)
    try:
        # Created first, so a missing API key is reported before any slow retrieval work.
        chat_model = None if retrieve_only else create_chat_model(settings)
    except ProviderError as error:
        _exit_with_error(str(error))

    models = ModelLoader(settings)
    get_reranker = models.reranker if settings.rerank.enabled else None
    try:
        with timed("load_index"):
            index = SearchIndex.load(settings, models.embedder)
        with timed("retrieve"):
            result = retrieve_with_rerank(
                index,
                question,
                settings.retrieval.mode,
                settings.retrieval.k,
                settings,
                get_reranker,
            )
        if chat_model is not None:
            with timed("generate"):
                answer = answer_question(question, result, chat_model)
    except (
        RetrievalError,
        VectorIndexError,
        EmbeddingError,
        RerankError,
        DeviceError,
        ProviderError,
        AnswerError,
    ) as error:
        _exit_with_error(str(error))

    if chat_model is None:
        _print_result(result, explain)
    elif as_json:
        typer.echo(answer.model_dump_json(indent=2))
    else:
        if explain:
            _print_result(result, explain=True)
            typer.echo("")
            typer.echo("-" * 72)
            typer.echo("")
        _print_answer(answer, {hit.chunk.id: hit for hit in result.hits})


@app.command(name="eval")
def eval_command(
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    dataset: Annotated[
        Path | None, typer.Option(help="Questions file to evaluate. Overrides eval.dataset.")
    ] = None,
    mode: Annotated[
        list[str] | None,
        typer.Option(
            help="vector, bm25 or hybrid; repeat for several. Overrides eval.modes. "
            "Checked like the config file."
        ),
    ] = None,
    rerank: Annotated[
        bool | None,
        typer.Option(
            "--rerank/--no-rerank",
            help="Compare each mode with and without reranking, and rerank before answering. "
            "Default: compare if rerank.model is set; answer as rerank.enabled says.",
        ),
    ] = None,
    provider: Annotated[
        ProviderName | None,
        typer.Option(help="anthropic or ollama, for the answers. Overrides generation.provider."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(help="Answer model name. Overrides the provider's configured model."),
    ] = None,
    retrieval_only: Annotated[
        bool,
        typer.Option(
            "--retrieval-only", help="Measure retrieval only: no answers, no model calls."
        ),
    ] = False,
    compare: Annotated[
        tuple[Path, Path] | None,
        typer.Option(
            metavar="CONFIG_A CONFIG_B",
            help="Run the same questions under two config files and show them side by side. "
            "Every other setting comes from those files.",
        ),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Measure retrieval and answers on the labelled question set.

    Retrieval: recall@k, MRR and nDCG@10 for each mode, with and without
    reranking (R8.1). Answers, from the pipeline `ask` uses: citation validity,
    faithfulness (checked by the judge model), abstention precision and recall,
    and a failure type for every failed question (R8.2, R9.1). Writes a results
    file to runs/ with the settings, git commit and timestamp (R8.4).

    With --compare, does all of that for two config files on the same questions
    and prints every metric and failure count side by side (R8.5).
    """
    configure_logging(verbose)
    if compare is not None:
        flags = {
            "--mode": mode, "--rerank/--no-rerank": rerank, "--provider": provider,
            "--model": model, "--retrieval-only": retrieval_only or None,
        }  # fmt: skip
        used = [flag for flag, value in flags.items() if value is not None]
        if used:
            _exit_with_error(
                f"--compare takes its settings from the two config files, so it can't be "
                f"combined with {', '.join(used)}. Change the files instead."
            )
        _compare(compare, dataset)
        return
    overrides: dict[str, dict[str, Any]] = {
        "eval": {"dataset": dataset, "modes": mode},
        "rerank": {"enabled": rerank},
        "generation": {"provider": provider},
    }
    settings = _load_settings_with_model(config, overrides, model)
    compare_rerank = rerank if rerank is not None else settings.rerank.model is not None
    answer_models = None if retrieval_only else _create_eval_models(settings)
    result = _evaluate(settings, compare_rerank, answer_models)
    run_file = save_run(result, settings.eval.runs_dir)

    breakdown_k = (
        settings.retrieval.k if settings.retrieval.k in settings.eval.ks else max(settings.eval.ks)
    )
    for line in format_run(result, breakdown_k):
        typer.echo(line)
    if result.answers is not None:
        typer.echo("")
        for line in format_answers(result.answers):
            typer.echo(line)
    typer.echo("")
    typer.echo(f"Saved {run_file}")


def _compare(configs: tuple[Path, Path], dataset: Path | None) -> None:
    """Evaluate two configurations on the same questions and print them side by side.

    The questions file is --dataset, or else config A's, for both. Every model
    is created before anything runs, so a missing API key for B is reported
    before A's run, not after it.
    """
    first = _load_settings_or_exit(configs[0], {"eval": {"dataset": dataset}})
    same_questions = {"eval": {"dataset": first.eval.dataset}}
    both = [first, _load_settings_or_exit(configs[1], same_questions)]
    answer_models = [_create_eval_models(settings) for settings in both]
    runs = []
    for label, path, settings, models in zip("AB", configs, both, answer_models, strict=True):
        typer.echo(f"{label}: {path}", err=True)
        runs.append(_evaluate(settings, settings.rerank.model is not None, models))
    comparison = Comparison(configs=[str(path) for path in configs], runs=runs)
    comparison_file = save_comparison(comparison, first.eval.runs_dir)

    for line in format_comparison(comparison):
        typer.echo(line)
    typer.echo("")
    typer.echo(f"Saved {comparison_file}")


def _create_eval_models(settings: Settings) -> tuple[ChatModel, ChatModel]:
    """The answer model and the judge, with eval's temperature and seed, or exit with
    a clear message (R11.5)."""
    sampling = settings.eval.sampling
    try:
        return create_chat_model(settings, sampling), create_judge_model(settings, sampling)
    except ProviderError as error:
        _exit_with_error(str(error))


def _evaluate(
    settings: Settings,
    compare_rerank: bool,
    answer_models: tuple[ChatModel, ChatModel] | None,
) -> RunResult:
    """Retrieval metrics for every configured mode, then, given an answer model and a
    judge, the answers. Exits with a clear message on any error."""
    models = ModelLoader(settings)
    questions_path = settings.eval.dataset
    try:
        with timed("load_index"):
            loaded = load_dataset(questions_path)
            index = SearchIndex.load(settings, models.embedder)
            check_against_index(loaded, load_chunks(settings.paths.index_dir), settings.chunking)
        rerank_stage = (
            RerankStage(models.reranker(), settings.rerank.candidates, settings.indexing)
            if compare_rerank
            else None
        )
        with timed("evaluate"):
            modes = evaluate_retrieval(
                loaded, index, settings.eval.modes, settings.eval.ks, rerank_stage=rerank_stage
            )
        answers = None
        if answer_models is not None:
            answer_model, judge = answer_models
            release_cached_gpu_memory()  # room for a local answer model to load on the GPU
            pipeline = AnswerPipeline(
                mode=settings.retrieval.mode,
                k=settings.retrieval.k,
                candidates=settings.rerank.candidates,
                indexing=settings.indexing,
                reranker=models.reranker() if settings.rerank.enabled else None,
            )
            typer.echo(
                f"Answering {len(loaded.questions)} questions with {answer_model.model} "
                f"via {answer_model.provider}, judged by {judge.model} via {judge.provider}...",
                err=True,
            )
            with timed("evaluate_answers"):
                answers = evaluate_answers(
                    loaded, index, pipeline, answer_model, judge, on_progress=_print_progress
                )
    except (
        DatasetError,
        RetrievalError,
        VectorIndexError,
        EmbeddingError,
        RerankError,
        DeviceError,
        ProviderError,
    ) as error:
        _exit_with_error(str(error))
    info = describe_run(settings, loaded, questions_path, datetime.now(UTC), models.devices())
    return RunResult(run=info, modes=modes, answers=answers)


def _print_progress(stage: Pass, position: int, total: int, outcome: QuestionOutcome) -> None:
    """e.g. "  answer [3/60] q003 answered (4.1 s)", then "  judge [3/60] q003 passed (6.2 s)"."""
    if outcome.error is not None:
        status = "not answered (error)"
    elif stage == "answer":
        status = outcome.answer.status.replace("_", " ") if outcome.answer else "?"
    elif outcome.classification is not None and outcome.classification.failure is not None:
        status = outcome.classification.failure
    else:
        status = "passed"
    seconds = (
        outcome.retrieval_ms + outcome.generation_ms if stage == "answer" else outcome.judge_ms
    )
    typer.echo(
        f"  {stage} [{position}/{total}] {outcome.question_id} {status} ({seconds / 1000:.1f} s)",
        err=True,
    )


@app.command()
def report(
    results_file: Annotated[
        Path, typer.Argument(help="A results file written by `rag eval` or `rag eval --compare`.")
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Where to write the page. Default: the results file, as .html."
        ),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Build a self-contained HTML failure report from a results file (R9.2).

    Run it from the project directory, so it can read chunk text from the index.
    """
    configure_logging(verbose)
    try:
        results = load_results(results_file)
    except ReportError as error:
        _exit_with_error(str(error))
    target = output or results_file.with_suffix(".html")
    write_atomically(target, render_report(results, results_file.name))
    typer.echo(f"Wrote {target}")


@app.command()
def review(
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    dataset: Annotated[
        Path | None, typer.Option(help="Questions file to review. Overrides eval.dataset.")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Check evaluation labels by hand, starting at the first unchecked question.

    Every change is saved immediately, so you can quit and resume later.
    """
    configure_logging(verbose)
    settings = _load_settings_or_exit(config, {"eval": {"dataset": dataset}})
    models = ModelLoader(settings)
    questions_path = settings.eval.dataset
    try:
        loaded = load_dataset(questions_path)
        index = SearchIndex.load(settings, models.embedder)
        chunks = load_chunks(settings.paths.index_dir)
        check_against_index(loaded, chunks, settings.chunking)
    except (DatasetError, RetrievalError, VectorIndexError, EmbeddingError, DeviceError) as error:
        _exit_with_error(str(error))
    if loaded.checked_count == len(loaded.questions):
        typer.echo(f"All {len(loaded.questions)} questions are already checked.")
        return

    def search(question: str) -> list[Chunk]:
        k = settings.eval.review_k + 10  # room for labelled chunks, which are filtered out
        return [hit.chunk for hit in index.retrieve(question, "hybrid", k).hits]

    summary = review_dataset(
        questions_path,
        {chunk.id: chunk for chunk in chunks},
        search,
        prompt=lambda text: str(typer.prompt(text)),
        echo=typer.echo,
        unlabelled_to_show=settings.eval.review_k,
    )
    typer.echo("")
    typer.echo(
        f"Accepted {summary.accepted}, skipped {summary.skipped}. "
        f"Checked by hand: {summary.checked} of {summary.total}. Saved to {questions_path}."
    )


def _print_answer(answer: Answer, hits: dict[str, Hit]) -> None:
    """The answer, the chunks it cites, any citation problems, then what the call cost."""
    if answer.status == "not_found":
        typer.echo(NOT_FOUND_TEXT)
        typer.echo(answer.text)
    else:
        typer.echo(answer.text)
        cited = [citation.chunk_id for citation in answer.citations if citation.valid]
        if cited:
            typer.echo("")
            typer.echo("Sources:")
            for chunk_id in cited:
                heading = HEADING_SEPARATOR.join(hits[chunk_id].chunk.heading_path)
                typer.echo(f"  [c:{chunk_id}] {heading}".rstrip())
    for chunk_id in answer.invalid_citations:
        typer.echo(f"Warning: the answer cites {chunk_id}, which it was never given.")
    if answer.uncited:
        typer.echo("Warning: the answer cites no chunks, so it can't be checked.")
    typer.echo("")
    typer.echo(_describe_call(answer))


def _describe_call(answer: Answer) -> str:
    call = answer.call
    if call is None:
        return "No chunks were retrieved, so no model was called."
    served = call.model if call.served_by == call.model else f"{call.served_by} (fallback)"
    cost = (
        f"${call.cost_usd:.4f}"
        if call.cost_usd is not None
        else f"cost unknown: no price for {call.served_by} in rag.toml"
    )
    return (
        f"{served} via {call.provider} | {call.input_tokens:,} tokens in, "
        f"{call.output_tokens:,} out | {call.latency_ms / 1000:.1f} s | {cost}"
    )


def _print_result(result: RetrievalResult, explain: bool) -> None:
    method = (
        result.mode if result.reranker is None else f"{result.mode}, reranked by {result.reranker}"
    )
    typer.echo(f"Top {len(result.hits)} of k={result.k} chunks ({method}) for: {result.query}")
    if not result.hits:
        typer.echo("No matching chunks.")
    for hit in result.hits:
        typer.echo("")
        typer.echo(f"{hit.rank}. [{hit.chunk.id}] {HEADING_SEPARATOR.join(hit.chunk.heading_path)}")
        if explain:
            _print_explanation(hit, result.mode)
        else:
            typer.echo(f"   {_snippet(hit.chunk.text)}")


def _print_explanation(hit: Hit, mode: RetrievalMode) -> None:
    """Scores, first-stage and per-retriever ranks, offsets and the chunk's full text."""
    if hit.retrieval_rank is None:
        details = [f"score={hit.score:.4f}"]
    else:
        details = [
            f"rerank={hit.score:.4f}",
            f"was {mode} #{hit.retrieval_rank} (score={hit.retrieval_score:.4f})",
        ]
    if hit.component_ranks:
        details += [
            f"{name} #{hit.component_ranks[name]}" if name in hit.component_ranks else f"{name} -"
            for name in ("vector", "bm25")
        ]
    details.append(f"chars {hit.chunk.start}-{hit.chunk.end}")
    typer.echo("   " + " | ".join(details))
    for line in hit.chunk.text.splitlines():
        typer.echo(f"   > {line}")


def _snippet(text: str, limit: int = 160) -> str:
    flat = normalize_whitespace(text)
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def _load_settings_with_model(
    path: Path, overrides: dict[str, dict[str, Any]], model: str | None
) -> Settings:
    """Load settings; `model`, if given, replaces the selected answer provider's model."""
    settings = _load_settings_or_exit(path, overrides)
    if model is None:
        return settings
    return _load_settings_or_exit(
        path, {**overrides, settings.generation.provider: {"model": model}}
    )


def _load_settings_or_exit(path: Path, overrides: dict[str, dict[str, Any]]) -> Settings:
    try:
        return load_settings(path, overrides)
    except ConfigError as error:
        _exit_with_error(str(error))


def _exit_with_error(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)
