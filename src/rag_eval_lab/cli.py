"""Command-line interface, exposed as the `rag` command (R10)."""

from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from rag_eval_lab import __version__
from rag_eval_lab.config import DEFAULT_CONFIG_PATH, ConfigError, Settings, load_settings
from rag_eval_lab.embedding import EmbeddingError, create_embedder
from rag_eval_lab.ingest import IngestError, ingest_directory
from rag_eval_lab.log import configure_logging, timed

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
    try:
        with timed("ingest"):
            report = ingest_directory(
                source_dir, settings, lambda: create_embedder(settings.embedding)
            )
    except (IngestError, EmbeddingError) as error:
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
    if report.failed:
        _exit_with_error(f"{len(report.failed)} file(s) could not be read; see the warnings above.")


def _load_settings_or_exit(path: Path, overrides: dict[str, dict[str, Any]]) -> Settings:
    try:
        return load_settings(path, overrides)
    except ConfigError as error:
        _exit_with_error(str(error))


def _exit_with_error(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)
