"""Tests for the command-line interface (R10)."""

from typer.testing import CliRunner

from rag_eval_lab import __version__
from rag_eval_lab.cli import app

runner = CliRunner()


def test_version_prints_package_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__
