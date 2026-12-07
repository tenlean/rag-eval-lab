"""Typed data passed between pipeline stages."""

from pydantic import BaseModel, ConfigDict

HeadingPath = tuple[str, ...]
"""The headings above a piece of text, outermost first, e.g. ("Guide", "Install")."""


class Block(BaseModel):
    """One paragraph, list item or code block inside a document.

    `start` and `end` are character offsets into `Document.text`, so the block's
    text is `document.text[start:end]`.
    """

    model_config = ConfigDict(frozen=True)

    heading_path: HeadingPath
    start: int
    end: int


class Document(BaseModel):
    """Clean text extracted from one source file, with its structure kept as blocks.

    Headings appear in `text` as their own lines but are not blocks; each block
    instead records the heading path it sits under.
    """

    model_config = ConfigDict(frozen=True)

    source: str
    """Path relative to the ingested directory, with forward slashes."""
    text: str
    blocks: list[Block]
