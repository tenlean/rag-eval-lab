"""Results files: each eval run is saved with what it was made with (R8.4).

A run is one JSON file holding everything needed to compare runs later: the
full settings, the git commit, a timestamp, which dataset was used, every
question's retrieved chunks and, unless only retrieval was evaluated, every
answer with its judgement and failure type.
"""

import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.answer_evaluation import AnswerEvalResult
from rag_eval_lab.config import Settings
from rag_eval_lab.dataset import EvalDataset
from rag_eval_lab.evaluation import ModeResult
from rag_eval_lab.files import write_atomically


class DatasetInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    name: str
    version: int
    sha256: str
    """Hash of the questions file, so a run can be tied to the exact labels used."""
    questions: int
    checked: int


class RunInfo(BaseModel):
    """What a run was made with (R8.4)."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    git_commit: str | None
    git_dirty: bool | None
    """True if there were uncommitted changes, so the commit alone doesn't describe the code."""
    dataset: DatasetInfo
    devices: dict[str, str] = {}
    """Where each neural model ran, e.g. {"embedding": "cuda (NVIDIA GeForce RTX 2070 SUPER)"}.
    Latency depends on it; models that weren't needed aren't listed."""
    settings: dict[str, Any]


class RunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    run: RunInfo
    modes: list[ModeResult]
    answers: AnswerEvalResult | None = None
    """None when only retrieval was evaluated."""


def describe_run(
    settings: Settings,
    dataset: EvalDataset,
    questions_path: Path,
    timestamp: datetime,
    devices: dict[str, str] | None = None,
) -> RunInfo:
    commit, dirty = git_state(Path.cwd())
    return RunInfo(
        timestamp=timestamp,
        git_commit=commit,
        git_dirty=dirty,
        dataset=DatasetInfo(
            path=questions_path.as_posix(),
            name=dataset.meta.name,
            version=dataset.meta.version,
            sha256=hashlib.sha256(questions_path.read_bytes()).hexdigest(),
            questions=len(dataset.questions),
            checked=dataset.checked_count,
        ),
        devices=devices or {},
        settings=settings.model_dump(mode="json"),
    )


def git_state(directory: Path) -> tuple[str | None, bool | None]:
    """The current commit and whether there are uncommitted changes, or (None, None)
    outside a git repository."""
    try:
        commit = _git(directory, "rev-parse", "HEAD")
        status = _git(directory, "status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status)


def _git(directory: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=directory, capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def save_run(result: RunResult, runs_dir: Path) -> Path:
    """Write `<UTC timestamp>_<short commit>.json` into `runs_dir`."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = result.run.timestamp.strftime("%Y%m%dT%H%M%SZ")
    commit = (result.run.git_commit or "nogit")[:7]
    path = runs_dir / f"{stamp}_{commit}.json"
    write_atomically(path, result.model_dump_json(indent=2) + "\n")
    return path


class Comparison(BaseModel):
    """Two runs of the same question set under two configurations (R8.5)."""

    model_config = ConfigDict(frozen=True)

    configs: list[str]
    """The two config files, in the order given."""
    runs: list[RunResult]
    """One run per config, in the same order."""


def save_comparison(comparison: Comparison, runs_dir: Path) -> Path:
    """Write `<UTC timestamp>_<short commit>_compare.json` into `runs_dir`."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    first = comparison.runs[0].run
    stamp = first.timestamp.strftime("%Y%m%dT%H%M%SZ")
    path = runs_dir / f"{stamp}_{(first.git_commit or 'nogit')[:7]}_compare.json"
    write_atomically(path, comparison.model_dump_json(indent=2) + "\n")
    return path
