"""Command-line interface, exposed as the `rag` command."""

from typing import Annotated

import typer

from rag_eval_lab import __version__

app = typer.Typer(
    help="Answer questions over documents with citations, and measure how well it works.",
    no_args_is_help=True,
)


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
