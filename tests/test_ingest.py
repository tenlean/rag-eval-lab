"""Tests for ingesting a directory into an index (R1.1, R1.3, R2.3, R3.1, R3.2)."""

from pathlib import Path

import pytest
from fakes import FakeEmbedder

from rag_eval_lab import ingest
from rag_eval_lab.config import (
    ChunkingSettings,
    EmbeddingSettings,
    IndexingSettings,
    PathSettings,
    Settings,
)
from rag_eval_lab.indexing import indexed_text
from rag_eval_lab.ingest import (
    CHUNKS_FILENAME,
    MANIFEST_FILENAME,
    IngestError,
    IngestReport,
    discover_files,
    ingest_directory,
    load_chunks,
)
from rag_eval_lab.models import Document
from rag_eval_lab.vector_store import VECTORS_FILENAME, NumpyVectorStore

ALL_SOURCES = ["guide.md", "manual.pdf", "notes.txt", "reference/api.html"]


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


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path / "index")


@pytest.fixture
def load_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record which files actually get parsed, to prove unchanged ones are skipped."""
    calls: list[str] = []
    real_load_document = ingest.load_document

    def recording_load_document(source: str, data: bytes) -> Document:
        calls.append(source)
        return real_load_document(source, data)

    monkeypatch.setattr(ingest, "load_document", recording_load_document)
    return calls


def test_first_run_ingests_every_supported_file(docs_dir: Path, settings: Settings) -> None:
    """R1.1: md, txt, html and pdf files are all loaded, including in subdirectories."""
    report = run_ingest(docs_dir, settings)

    assert report.added == ALL_SOURCES
    assert report.failed == {}
    chunks = load_chunks(settings.paths.index_dir)
    assert len(chunks) == report.chunk_count
    assert sorted({chunk.source for chunk in chunks}) == ALL_SOURCES


def test_unsupported_and_hidden_files_are_ignored(docs_dir: Path) -> None:
    (docs_dir / "data.csv").write_text("a,b\n")
    (docs_dir / ".hidden.md").write_text("# Secret\n")
    (docs_dir / ".git").mkdir()
    (docs_dir / ".git" / "README.md").write_text("# Not docs\n")

    sources = [source for _, source in discover_files(docs_dir)]

    assert sources == ALL_SOURCES


def test_rerun_skips_unchanged_files(
    docs_dir: Path, settings: Settings, load_calls: list[str]
) -> None:
    """R1.3: a second run parses nothing and leaves the index byte-for-byte the same."""
    run_ingest(docs_dir, settings)
    chunks_file = settings.paths.index_dir / CHUNKS_FILENAME
    first_bytes = chunks_file.read_bytes()
    load_calls.clear()

    report = run_ingest(docs_dir, settings)

    assert load_calls == []
    assert report.unchanged == ALL_SOURCES
    assert report.added == report.updated == report.removed == []
    assert chunks_file.read_bytes() == first_bytes


def test_changed_file_is_reparsed_alone(
    docs_dir: Path, settings: Settings, load_calls: list[str]
) -> None:
    """R1.3: only the file whose content hash changed is parsed again."""
    run_ingest(docs_dir, settings)
    (docs_dir / "notes.txt").write_text("Completely new notes.\n")
    load_calls.clear()

    report = run_ingest(docs_dir, settings)

    assert load_calls == ["notes.txt"]
    assert report.updated == ["notes.txt"]
    notes = [c for c in load_chunks(settings.paths.index_dir) if c.source == "notes.txt"]
    assert [chunk.text for chunk in notes] == ["Completely new notes."]


def test_touching_a_file_without_changing_it_is_not_a_change(
    docs_dir: Path, settings: Settings, load_calls: list[str]
) -> None:
    """R1.3: the decision is based on content, not modification time."""
    run_ingest(docs_dir, settings)
    path = docs_dir / "notes.txt"
    path.write_bytes(path.read_bytes())
    load_calls.clear()

    report = run_ingest(docs_dir, settings)

    assert load_calls == []
    assert "notes.txt" in report.unchanged


def test_deleted_file_has_its_chunks_removed(docs_dir: Path, settings: Settings) -> None:
    run_ingest(docs_dir, settings)
    (docs_dir / "notes.txt").unlink()

    report = run_ingest(docs_dir, settings)

    assert report.removed == ["notes.txt"]
    assert "notes.txt" not in {c.source for c in load_chunks(settings.paths.index_dir)}


def test_changed_chunk_settings_rechunk_every_file(
    docs_dir: Path, tmp_path: Path, load_calls: list[str]
) -> None:
    """R2.2: chunk IDs depend on the settings, so new settings mean new chunks everywhere."""
    index_dir = tmp_path / "index"
    run_ingest(docs_dir, make_settings(index_dir, chunk_size=1000))
    load_calls.clear()

    report = run_ingest(docs_dir, make_settings(index_dir, chunk_size=40, chunk_overlap=5))

    assert sorted(load_calls) == ALL_SOURCES
    assert report.updated == ALL_SOURCES
    assert all(len(chunk.text) <= 40 for chunk in load_chunks(index_dir))


def test_missing_chunks_file_triggers_rebuild(
    docs_dir: Path, settings: Settings, load_calls: list[str]
) -> None:
    """If chunks.jsonl is lost, the manifest alone must not make files look up to date."""
    run_ingest(docs_dir, settings)
    (settings.paths.index_dir / CHUNKS_FILENAME).unlink()
    load_calls.clear()

    report = run_ingest(docs_dir, settings)

    assert sorted(load_calls) == ALL_SOURCES
    assert len(load_chunks(settings.paths.index_dir)) == report.chunk_count


def test_unreadable_file_is_reported_and_others_still_ingested(
    docs_dir: Path, settings: Settings
) -> None:
    (docs_dir / "broken.txt").write_bytes(b"\xff\xfe\xfa")

    report = run_ingest(docs_dir, settings)

    assert list(report.failed) == ["broken.txt"]
    assert "not valid UTF-8" in report.failed["broken.txt"]
    assert report.added == ALL_SOURCES


def test_same_directory_gives_identical_index_files(docs_dir: Path, tmp_path: Path) -> None:
    """R2.3: two independent ingests of the same files produce byte-identical output."""
    first, second = tmp_path / "first", tmp_path / "second"

    run_ingest(docs_dir, make_settings(first))
    run_ingest(docs_dir, make_settings(second))

    for name in (CHUNKS_FILENAME, MANIFEST_FILENAME):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_missing_source_directory_is_an_error(tmp_path: Path, settings: Settings) -> None:
    with pytest.raises(IngestError, match="Not a directory"):
        run_ingest(tmp_path / "nope", settings)


class CountingFactory:
    """An embedder factory that counts how often the model would be loaded."""

    def __init__(self, embedder: FakeEmbedder) -> None:
        self.embedder = embedder
        self.calls = 0

    def __call__(self) -> FakeEmbedder:
        self.calls += 1
        return self.embedder


def test_every_chunk_gets_a_vector_recorded_with_its_model(
    docs_dir: Path, settings: Settings
) -> None:
    """R3.1, R3.2: vectors are stored in chunk order, labelled with the model."""
    run_ingest(docs_dir, settings)

    store = NumpyVectorStore.load(settings.paths.index_dir)
    chunks = load_chunks(settings.paths.index_dir)
    assert store.chunk_ids == [chunk.id for chunk in chunks]
    assert store.model == "fake-model"
    assert store.dimension == 64


def test_chunks_are_embedded_with_their_heading_path(docs_dir: Path, settings: Settings) -> None:
    embedder = FakeEmbedder()

    run_ingest(docs_dir, settings, embedder)

    chunks = load_chunks(settings.paths.index_dir)
    assert embedder.embedded_documents == [indexed_text(c, settings.indexing) for c in chunks]
    assert any(
        text.startswith("Widget guide > Installing\n\n") for text in embedder.embedded_documents
    )


def test_rerun_does_not_load_the_model(docs_dir: Path, settings: Settings) -> None:
    """R1.3, R3.1: with nothing new to embed, the slow model load is skipped entirely."""
    run_ingest(docs_dir, settings)
    factory = CountingFactory(FakeEmbedder())

    report = ingest_directory(docs_dir, settings, factory)

    assert factory.calls == 0
    assert report.embedded_count == 0


def test_only_changed_chunks_are_embedded(docs_dir: Path, settings: Settings) -> None:
    """R3.1: unchanged chunks reuse their stored vectors."""
    run_ingest(docs_dir, settings)
    (docs_dir / "notes.txt").write_text("Completely new notes.\n")
    embedder = FakeEmbedder()

    report = run_ingest(docs_dir, settings, embedder)

    assert embedder.embedded_documents == ["Completely new notes."]
    assert report.embedded_count == 1


def test_changing_the_model_re_embeds_everything(docs_dir: Path, tmp_path: Path) -> None:
    """R3.2: vectors from another model are never reused."""
    index_dir = tmp_path / "index"
    first = run_ingest(docs_dir, make_settings(index_dir, model="model-a"))

    second = run_ingest(docs_dir, make_settings(index_dir, model="model-b"))

    assert second.embedded_count == first.embedded_count == first.chunk_count
    assert NumpyVectorStore.load(index_dir).model == "model-b"


def test_changing_indexed_text_re_embeds_only_affected_chunks(
    docs_dir: Path, tmp_path: Path
) -> None:
    """Turning heading paths off changes the text of chunks that have headings, so
    only those are embedded again; chunks without headings keep their vectors."""
    index_dir = tmp_path / "index"
    run_ingest(docs_dir, make_settings(index_dir, include_heading_path=True))
    embedder = FakeEmbedder()

    run_ingest(docs_dir, make_settings(index_dir, include_heading_path=False), embedder)

    chunks = load_chunks(index_dir)
    assert embedder.embedded_documents == [c.text for c in chunks if c.heading_path]
    assert len(embedder.embedded_documents) < len(chunks)


def test_damaged_vectors_are_rebuilt(docs_dir: Path, settings: Settings) -> None:
    run_ingest(docs_dir, settings)
    (settings.paths.index_dir / VECTORS_FILENAME).write_bytes(b"garbage")

    report = run_ingest(docs_dir, settings)

    assert report.embedded_count == report.chunk_count
    assert NumpyVectorStore.load(settings.paths.index_dir).chunk_ids
