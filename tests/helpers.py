"""Helpers for building settings and indexes in tests."""

from pathlib import Path

from fakes import FakeEmbedder

from rag_eval_lab.config import (
    ChunkingSettings,
    EmbeddingSettings,
    IndexingSettings,
    PathSettings,
    Settings,
)
from rag_eval_lab.ingest import IngestReport, ingest_directory


def make_settings(
    index_dir: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    model: str = "fake-model",
    include_heading_path: bool = True,
) -> Settings:
    return Settings(
        paths=PathSettings(index_dir=index_dir),
        chunking=ChunkingSettings(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
        embedding=EmbeddingSettings(model=model),
        indexing=IndexingSettings(include_heading_path=include_heading_path),
    )


def run_ingest(
    source_dir: Path, settings: Settings, embedder: FakeEmbedder | None = None
) -> IngestReport:
    embedder = embedder or FakeEmbedder(model_name=settings.embedding.model)
    return ingest_directory(source_dir, settings, lambda: embedder)
