"""Split documents into chunks: by structure first, then by size (R2.1 to R2.3).

1. Blocks are grouped into sections by heading path. A chunk never crosses a
   heading.
2. Within a section, consecutive blocks are packed together while they fit in
   `chunk_size` characters.
3. A single block longer than `chunk_size` is cut into windows that overlap by
   `chunk_overlap` characters, breaking at whitespace where possible.

Every step is a pure function of the document text and the settings, so the
same input always gives the same chunks and IDs (R2.3).
"""

from itertools import groupby

from rag_eval_lab.config import ChunkingSettings
from rag_eval_lab.models import Block, Chunk, Document, HeadingPath

Span = tuple[int, int]


def chunk_document(document: Document, settings: ChunkingSettings) -> list[Chunk]:
    """Split one document into chunks with stable IDs."""
    chunks: list[Chunk] = []
    for heading_path, section_blocks in groupby(document.blocks, key=lambda b: b.heading_path):
        for start, end in _pack_section(document.text, list(section_blocks), settings):
            chunks.append(_make_chunk(document, len(chunks), heading_path, start, end))
    return chunks


def make_chunk_id(source: str, index: int) -> str:
    return f"{source}#{index}"


def _make_chunk(
    document: Document, index: int, heading_path: HeadingPath, start: int, end: int
) -> Chunk:
    return Chunk(
        id=make_chunk_id(document.source, index),
        source=document.source,
        index=index,
        heading_path=heading_path,
        start=start,
        end=end,
        text=document.text[start:end],
    )


def _pack_section(text: str, blocks: list[Block], settings: ChunkingSettings) -> list[Span]:
    """Pack a section's blocks into spans of at most `chunk_size` characters."""
    spans: list[Span] = []
    current: Span | None = None
    for block in blocks:
        if block.end - block.start > settings.chunk_size:
            if current is not None:
                spans.append(current)
                current = None
            spans.extend(_split_long_block(text, block.start, block.end, settings))
        elif current is not None and block.end - current[0] <= settings.chunk_size:
            current = (current[0], block.end)
        else:
            if current is not None:
                spans.append(current)
            current = (block.start, block.end)
    if current is not None:
        spans.append(current)
    return spans


def _split_long_block(text: str, start: int, end: int, settings: ChunkingSettings) -> list[Span]:
    """Cut one oversized block into overlapping windows, preferring to end on a whole word.

    Each window ends after the previous one did and starts after the previous
    one started, so the loop always makes progress.
    """
    size, overlap = settings.chunk_size, settings.chunk_overlap
    spans: list[Span] = []
    position = start
    previous_cut = start
    while end - position > size:
        earliest_cut = max(position + overlap, previous_cut) + 1
        cut = _last_word_end(text, earliest_cut, position + size)
        if cut is None:
            cut = position + size  # no word ends in range: cut through the text
        chunk_end = _strip_end(text, position, cut)
        # A hard cut inside a run of whitespace can strip back to nothing new.
        if chunk_end > max(position, spans[-1][1] if spans else start):
            spans.append((position, chunk_end))
        previous_cut = cut
        position = _window_start(text, cut - overlap, position, end)
    spans.append((position, end))
    return spans


def _last_word_end(text: str, low: int, high: int) -> int | None:
    """The last index in [low, high] where a word ends: whitespace right after non-whitespace.

    A window ending there finishes on a complete word. `high` is inclusive so a
    window can end exactly at its size limit when a space follows.
    """
    for index in range(high, low - 1, -1):
        if text[index].isspace() and not text[index - 1].isspace():
            return index
    return None


def _strip_end(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _window_start(text: str, position: int, previous_start: int, end: int) -> int:
    """Where the next window starts: `position`, moved back to the start of its word.

    Moving back means the overlap is never shorter than `chunk_overlap`. It never
    moves back as far as `previous_start`, so the windows always make progress.
    Leading whitespace is skipped, up to the block's `end`, so a window never
    starts with a space.
    """
    start = position
    while start > previous_start and not text[start - 1].isspace():
        start -= 1
    if start == previous_start:
        start = position  # one very long word: cutting through it is unavoidable
    while start < end and text[start].isspace():
        start += 1
    return start
