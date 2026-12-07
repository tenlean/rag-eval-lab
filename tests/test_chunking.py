"""Tests for splitting documents into chunks (R2.1, R2.2, R2.3)."""

import random
from itertools import pairwise

from conftest import FIXTURE_DOCS

from rag_eval_lab.chunking import chunk_document
from rag_eval_lab.config import ChunkingSettings
from rag_eval_lab.loaders import DocumentBuilder, load_document
from rag_eval_lab.models import Document


def guide() -> Document:
    return load_document("guide.md", (FIXTURE_DOCS / "guide.md").read_bytes())


def one_paragraph(text: str, source: str = "doc.txt") -> Document:
    builder = DocumentBuilder()
    builder.paragraph(text)
    return builder.build(source)


def test_same_input_gives_same_chunks_and_ids() -> None:
    """R2.3: chunking is deterministic, including across separate loads of the file."""
    settings = ChunkingSettings(chunk_size=80, chunk_overlap=10)

    first = chunk_document(guide(), settings)
    second = chunk_document(guide(), settings)

    assert first == second
    assert [chunk.id for chunk in first] == [f"guide.md#{index}" for index in range(len(first))]


def test_chunk_records_source_heading_path_and_offsets() -> None:
    """R2.2: each chunk has its source, heading path and character offsets."""
    document = guide()

    chunks = chunk_document(document, ChunkingSettings(chunk_size=1000, chunk_overlap=0))

    assert chunks[1].id == "guide.md#1"
    assert chunks[1].source == "guide.md"
    assert chunks[1].heading_path == ("Widget guide", "Installing")
    for chunk in chunks:
        assert chunk.text == document.text[chunk.start : chunk.end]


def test_small_blocks_in_a_section_are_packed_together() -> None:
    """R2.1: paragraphs under one heading share a chunk while they fit."""
    chunks = chunk_document(guide(), ChunkingSettings(chunk_size=1000, chunk_overlap=0))

    installing = [chunk for chunk in chunks if chunk.heading_path[-1] == "Installing"]
    assert len(installing) == 1
    assert installing[0].text.startswith("Install the widget with pip:")
    assert installing[0].text.endswith("Works on macOS")


def test_chunks_never_cross_a_heading() -> None:
    """R2.1: structure comes first, so each section starts a new chunk however small."""
    chunks = chunk_document(guide(), ChunkingSettings(chunk_size=1000, chunk_overlap=0))

    assert [chunk.heading_path for chunk in chunks] == [
        ("Widget guide",),
        ("Widget guide", "Installing"),
        ("Widget guide", "Configuring"),
        ("Widget guide", "Configuring", "Advanced"),
    ]


def test_blocks_are_split_into_separate_chunks_when_they_do_not_fit() -> None:
    """R2.1: the chunk size from config limits how many blocks are packed together."""
    builder = DocumentBuilder()
    for text in ("a" * 30, "b" * 30, "c" * 30):
        builder.paragraph(text)

    chunks = chunk_document(
        builder.build("doc.txt"), ChunkingSettings(chunk_size=70, chunk_overlap=0)
    )

    assert [chunk.text for chunk in chunks] == ["a" * 30 + "\n\n" + "b" * 30, "c" * 30]


def test_long_paragraph_is_split_at_word_boundaries_with_overlap() -> None:
    """R2.1: a paragraph over the size limit is cut into overlapping windows."""
    text = " ".join(f"word{i}" for i in range(40))
    settings = ChunkingSettings(chunk_size=60, chunk_overlap=15)

    chunks = chunk_document(one_paragraph(text), settings)

    assert len(chunks) > 1
    assert chunks[0].text == "word0 word1 word2 word3 word4 word5 word6 word7 word8 word9"
    assert chunks[1].text.startswith("word7 ")
    assert chunks[-1].text.endswith("word39")
    for previous, current in pairwise(chunks):
        assert previous.end - current.start >= settings.chunk_overlap
        assert text[current.start - 1] == " "


def test_word_longer_than_chunk_size_is_cut_through() -> None:
    chunks = chunk_document(
        one_paragraph("x" * 130), ChunkingSettings(chunk_size=60, chunk_overlap=15)
    )

    assert [(chunk.start, chunk.end) for chunk in chunks] == [(0, 60), (45, 105), (90, 130)]


def test_document_without_blocks_has_no_chunks() -> None:
    assert chunk_document(DocumentBuilder().build("empty.txt"), ChunkingSettings()) == []


def test_invariants_hold_for_random_documents() -> None:
    """R2.1, R2.2: for many random documents and settings, every chunk respects the
    size limit, slices its text from the document, stays within one section, and
    moves strictly forward, and together the chunks cover every non-whitespace
    character of every block."""
    rng = random.Random(1234)
    words = ["a", "bb", "widget", "configuration", "x" * 40, "\n", "  "]

    for _ in range(200):
        builder = DocumentBuilder()
        for _ in range(rng.randint(0, 6)):
            if rng.random() < 0.3:
                builder.heading(rng.randint(1, 3), rng.choice(["Intro", "Usage", "Notes"]))
            paragraph = " ".join(rng.choice(words) for _ in range(rng.randint(1, 80)))
            if rng.random() < 0.2:
                builder.preformatted(paragraph)
            else:
                builder.paragraph(paragraph)
        document = builder.build("random.md")
        size = rng.randint(20, 200)
        settings = ChunkingSettings(chunk_size=size, chunk_overlap=rng.randint(0, size - 1))

        chunks = chunk_document(document, settings)

        for previous, current in pairwise(chunks):
            assert previous.start < current.start
            assert previous.end < current.end
        covered: set[int] = set()
        for chunk in chunks:
            assert 0 < len(chunk.text) <= settings.chunk_size
            assert chunk.text == document.text[chunk.start : chunk.end]
            assert chunk.text == chunk.text.rstrip()
            starts_a_block = any(block.start == chunk.start for block in document.blocks)
            assert starts_a_block or not chunk.text[0].isspace()  # code keeps its indent
            covered.update(range(chunk.start, chunk.end))
        for block in document.blocks:
            for position in range(block.start, block.end):
                if not document.text[position].isspace():
                    assert position in covered
            containing = [c for c in chunks if c.start <= block.start < c.end]
            assert all(c.heading_path == block.heading_path for c in containing)
