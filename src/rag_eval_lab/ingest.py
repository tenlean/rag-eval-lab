"""Ingest a directory: load, chunk and save every supported file (R1.1 to R1.3).

The index directory holds two files:

- `chunks.jsonl`: every chunk, one JSON object per line, sorted by source and index.
- `manifest.json`: the chunking settings used, and each file's content hash.

On a re-run, a file whose content hash matches the manifest keeps its existing
chunks without being parsed again. If the chunking settings changed, every file
is re-chunked, because chunk boundaries and IDs depend on them.

The index always mirrors one directory: files missing from the latest run have
their chunks removed.
"""

import hashlib
import logging
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from rag_eval_lab.chunking import chunk_document
from rag_eval_lab.config import ChunkingSettings, Settings
from rag_eval_lab.loaders import SUPPORTED_SUFFIXES, DocumentLoadError, load_document
from rag_eval_lab.log import timed
from rag_eval_lab.models import Chunk

CHUNKS_FILENAME = "chunks.jsonl"
MANIFEST_FILENAME = "manifest.json"

logger = logging.getLogger(__name__)


class IngestError(Exception):
    """Raised when ingestion can't start, e.g. the source directory doesn't exist."""


class ManifestEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    content_hash: str
    chunk_count: int


class Manifest(BaseModel):
    """What the saved chunks were built from."""

    model_config = ConfigDict(frozen=True)

    chunking: ChunkingSettings
    files: dict[str, ManifestEntry]


class IngestReport(BaseModel):
    """What happened to each file during one ingest run."""

    added: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []
    removed: list[str] = []
    failed: dict[str, str] = {}
    """Source path mapped to the error message."""
    chunk_count: int = 0


def ingest_directory(source_dir: Path, settings: Settings) -> IngestReport:
    """Bring the index in `settings.paths.index_dir` up to date with `source_dir`."""
    if not source_dir.is_dir():
        raise IngestError(f"Not a directory: {source_dir}")
    index_dir = settings.paths.index_dir
    with timed("load_previous_index"):
        previous_manifest, previous_chunks = _load_previous(index_dir, settings.chunking)
    with timed("discover_files"):
        files = discover_files(source_dir)

    report = IngestReport()
    entries: dict[str, ManifestEntry] = {}
    chunks: list[Chunk] = []
    with timed("load_and_chunk"):
        for path, source in files:
            data = path.read_bytes()
            content_hash = hashlib.sha256(data).hexdigest()
            previous = previous_manifest.get(source)
            saved_chunks = previous_chunks.get(source, [])
            if _can_reuse(previous, content_hash, saved_chunks):
                report.unchanged.append(source)
                file_chunks = saved_chunks
            else:
                try:
                    file_chunks = chunk_document(load_document(source, data), settings.chunking)
                except DocumentLoadError as error:
                    logger.warning("Skipping %s: %s", source, error)
                    report.failed[source] = str(error)
                    continue
                (report.added if previous is None else report.updated).append(source)
            logger.debug("file=%s chunks=%d", source, len(file_chunks))
            entries[source] = ManifestEntry(content_hash=content_hash, chunk_count=len(file_chunks))
            chunks.extend(file_chunks)

    report.removed = sorted(set(previous_manifest) - set(entries) - set(report.failed))
    report.chunk_count = len(chunks)
    with timed("save_index"):
        _save(index_dir, Manifest(chunking=settings.chunking, files=entries), chunks)
    return report


def discover_files(source_dir: Path) -> list[tuple[Path, str]]:
    """Supported files under `source_dir`, sorted, each with its relative POSIX path.

    Hidden files and directories (names starting with ".") are skipped.
    """
    found: list[tuple[Path, str]] = []
    for path in source_dir.rglob("*"):
        relative = path.relative_to(source_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            found.append((path, relative.as_posix()))
    return sorted(found, key=lambda item: item[1])


def load_chunks(index_dir: Path) -> list[Chunk]:
    """Read every saved chunk from an index directory."""
    path = index_dir / CHUNKS_FILENAME
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        return [Chunk.model_validate_json(line) for line in file if line.strip()]


def _load_previous(
    index_dir: Path, chunking: ChunkingSettings
) -> tuple[dict[str, ManifestEntry], dict[str, list[Chunk]]]:
    """The previous run's manifest entries and chunks, or nothing if they can't be reused."""
    manifest_path = index_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {}, {}
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.chunking != chunking:
        # Keep the entries so files report as updated, but return no chunks to reuse.
        logger.info("Chunking settings changed; re-chunking every file")
        return dict(manifest.files), {}

    chunks_by_source: dict[str, list[Chunk]] = {}
    for chunk in load_chunks(index_dir):
        chunks_by_source.setdefault(chunk.source, []).append(chunk)
    return dict(manifest.files), chunks_by_source


def _can_reuse(
    previous: ManifestEntry | None, content_hash: str, saved_chunks: list[Chunk]
) -> bool:
    """A file's saved chunks are reused only if its content is unchanged and they're all there.

    The chunk count check also catches a missing or damaged `chunks.jsonl`.
    """
    return (
        previous is not None
        and previous.content_hash == content_hash
        and previous.chunk_count == len(saved_chunks)
    )


def _save(index_dir: Path, manifest: Manifest, chunks: list[Chunk]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(chunks, key=lambda chunk: (chunk.source, chunk.index))
    _write_atomically(
        index_dir / CHUNKS_FILENAME, "".join(chunk.model_dump_json() + "\n" for chunk in ordered)
    )
    _write_atomically(index_dir / MANIFEST_FILENAME, manifest.model_dump_json(indent=2) + "\n")


def _write_atomically(path: Path, text: str) -> None:
    """Write to a temporary file, then rename it, so a crash never leaves a half-written file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
