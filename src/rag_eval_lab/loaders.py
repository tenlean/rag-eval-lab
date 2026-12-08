"""Turn source files into clean, structured documents (R1.1, R1.2).

Each format has its own parser, but they all feed a shared `DocumentBuilder`,
which owns the text layout and character offsets. That keeps the offset logic
in one place, whatever the input format.
"""

import io
import re
from pathlib import PurePosixPath

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PreformattedString, Tag
from markdown_it import MarkdownIt
from markdown_it.token import Token
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from rag_eval_lab.models import Block, Document, HeadingPath

SUPPORTED_SUFFIXES = frozenset({".md", ".txt", ".pdf", ".html"})

BLOCK_SEPARATOR = "\n\n"

_FRONT_MATTER = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.DOTALL)
_BLANK_LINE = re.compile(r"\n\s*\n")

# MkDocs Material block syntax: `!!! note "Optional title"` / `??? tip` admonitions
# and `=== "Tab label"` content tabs. Each owns the lines below it that are indented
# 4 spaces more than the marker; the marker itself may be indented (e.g. in a list).
_MKDOCS_ADMONITION = re.compile(
    r'^(?P<indent> *)(?:!!!|\?\?\?\+?)\s*[\w-]+(?:\s+"(?P<title>[^"]*)")?\s*$'
)
_MKDOCS_TAB = re.compile(r'^(?P<indent> *)===\+?\s+"(?P<title>[^"]*)"\s*$')
_MKDOCS_SNIPPET = re.compile(r"^\s*-{2}8<-{2}")
_MKDOCS_INDENT = "    "
_FENCE_OPEN = re.compile(r"^\s*(?P<fence>`{3,}|~{3,})")

# HTML elements whose contents are never document text.
_HTML_SKIPPED_TAGS = ("script", "style", "nav", "footer", "noscript", "template")
# HTML elements that start a new block of text.
_HTML_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "dd", "details", "div", "dl", "dt",
        "fieldset", "figcaption", "figure", "form", "header", "hr", "li", "main", "ol",
        "p", "section", "summary", "table", "tbody", "thead", "tfoot", "tr", "ul",
    }
)  # fmt: skip
_HTML_HEADING_TAGS = {f"h{level}": level for level in range(1, 7)}


class DocumentLoadError(Exception):
    """Raised when a file can't be read or parsed."""


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace (including newlines) into one space."""
    return " ".join(text.split())


class DocumentBuilder:
    """Collects headings and blocks in reading order and lays them out as text.

    Headings and blocks are joined by blank lines. Each block remembers the
    heading path that was open when it was added.
    """

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0
        self._headings: list[tuple[int, str]] = []
        self._blocks: list[Block] = []

    def heading(self, level: int, text: str) -> None:
        """Open a heading, closing any open headings at the same or a deeper level."""
        text = normalize_whitespace(text)
        if not text:
            return
        while self._headings and self._headings[-1][0] >= level:
            self._headings.pop()
        self._headings.append((level, text))
        self._append(text)

    def paragraph(self, text: str) -> None:
        """Add prose. Whitespace is collapsed, since line breaks in prose carry no meaning."""
        self._add_block(normalize_whitespace(text))

    def preformatted(self, text: str) -> None:
        """Add code or other preformatted text, keeping its line breaks and indentation."""
        lines = [line.rstrip() for line in text.splitlines()]
        self._add_block("\n".join(lines).strip("\n"))

    def build(self, source: str) -> Document:
        return Document(source=source, text="".join(self._parts), blocks=list(self._blocks))

    def _add_block(self, text: str) -> None:
        if not text.strip():
            return
        start, end = self._append(text)
        self._blocks.append(Block(heading_path=self._heading_path(), start=start, end=end))

    def _append(self, text: str) -> tuple[int, int]:
        if self._parts:
            self._parts.append(BLOCK_SEPARATOR)
            self._length += len(BLOCK_SEPARATOR)
        start = self._length
        self._parts.append(text)
        self._length += len(text)
        return start, self._length

    def _heading_path(self) -> HeadingPath:
        return tuple(text for _, text in self._headings)


def load_document(source: str, data: bytes) -> Document:
    """Parse a file's bytes into a Document, choosing the parser by file extension.

    `source` is the file's path relative to the ingested directory.
    """
    suffix = PurePosixPath(source).suffix.lower()
    builder = DocumentBuilder()
    if suffix == ".md":
        _parse_markdown(_decode(source, data), builder)
    elif suffix == ".txt":
        _parse_plain_text(_decode(source, data), builder)
    elif suffix == ".html":
        _parse_html(data, builder)
    elif suffix == ".pdf":
        _parse_pdf(source, data, builder)
    else:
        raise DocumentLoadError(f"{source}: unsupported file type {suffix!r}")
    return builder.build(source)


def _decode(source: str, data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentLoadError(f"{source}: not valid UTF-8 ({error})") from error


def _parse_plain_text(text: str, builder: DocumentBuilder) -> None:
    for paragraph in _BLANK_LINE.split(text):
        builder.paragraph(paragraph)


def _parse_markdown(text: str, builder: DocumentBuilder) -> None:
    text = _expand_mkdocs_blocks(_FRONT_MATTER.sub("", text, count=1))
    tokens = MarkdownIt("commonmark").parse(text)
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            builder.heading(int(token.tag[1:]), _markdown_inline_text(tokens[index + 1]))
        elif token.type == "inline" and tokens[index - 1].type != "heading_open":
            builder.paragraph(_markdown_inline_text(token))
        elif token.type in ("fence", "code_block"):
            builder.preformatted(token.content)
        elif token.type == "html_block":
            builder.paragraph(BeautifulSoup(token.content, "html.parser").get_text(" "))


def _expand_mkdocs_blocks(text: str) -> str:
    """Rewrite MkDocs admonitions and content tabs as plain Markdown.

    CommonMark reads their indented bodies as code blocks. This removes the extra
    4 spaces of indentation so the body is parsed as normal Markdown at the
    marker's own level (which keeps it inside a list item, for example). A tab's
    label (e.g. "Windows") or an admonition's title is kept as a paragraph.
    `--8<--` snippet includes, which point at files outside the document, are
    dropped. Blocks can nest (tabs inside admonitions), so bodies are expanded
    recursively. Nothing inside a fenced code block is touched.
    """
    lines = text.splitlines()
    output: list[str] = []
    open_fence: str | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if open_fence is not None:
            if _closes_fence(line, open_fence):
                open_fence = None
            output.append(line)
            continue
        fence = _FENCE_OPEN.match(line)
        if fence is not None:
            open_fence = fence.group("fence")
            output.append(line)
            continue
        if _MKDOCS_SNIPPET.match(line):
            continue
        marker = _MKDOCS_ADMONITION.match(line) or _MKDOCS_TAB.match(line)
        if marker is None:
            output.append(line)
            continue
        indent = marker.group("indent")
        body_prefix = indent + _MKDOCS_INDENT
        body: list[str] = []
        while index < len(lines) and (
            not lines[index].strip() or lines[index].startswith(body_prefix)
        ):
            body.append(lines[index].removeprefix(body_prefix))
            index += 1
        if marker.group("title"):
            output += ["", indent + marker.group("title"), ""]
        expanded = _expand_mkdocs_blocks("\n".join(body)).splitlines()
        output += ["", *[indent + part if part.strip() else "" for part in expanded], ""]
    return "\n".join(output)


def _closes_fence(line: str, fence: str) -> bool:
    """CommonMark: a fence closes only on a line of the same character, at least as long.

    So a traceback underline like `~~~~^^^^` inside a backtick fence doesn't close it.
    """
    stripped = line.strip()
    return len(stripped) >= len(fence) and set(stripped) == {fence[0]}


def _markdown_inline_text(token: Token) -> str:
    """Plain text of an inline token: formatting and link targets dropped, image alt kept."""
    parts: list[str] = []
    for child in token.children or []:
        if child.type in ("text", "code_inline"):
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
        elif child.type == "image":
            parts.append(_markdown_inline_text(child))
    return "".join(parts)


def _parse_html(data: bytes, builder: DocumentBuilder) -> None:
    soup = BeautifulSoup(data, "html.parser")
    for element in soup.find_all(_HTML_SKIPPED_TAGS):
        element.decompose()
    root = soup.body or soup
    walker = _HtmlWalker(builder)
    walker.walk(root)
    walker.flush()


class _HtmlWalker:
    """Walks the HTML tree, gathering inline text until a block element ends it."""

    def __init__(self, builder: DocumentBuilder) -> None:
        self._builder = builder
        self._inline_text: list[str] = []

    def walk(self, node: Tag) -> None:
        for child in node.children:
            if isinstance(child, PreformattedString):
                continue  # comments, doctypes and similar markup
            if isinstance(child, NavigableString):
                self._inline_text.append(str(child))
            elif isinstance(child, Tag):
                self._visit_tag(child)

    def flush(self) -> None:
        self._builder.paragraph("".join(self._inline_text))
        self._inline_text.clear()

    def _visit_tag(self, tag: Tag) -> None:
        if tag.name in _HTML_HEADING_TAGS:
            self.flush()
            self._builder.heading(_HTML_HEADING_TAGS[tag.name], tag.get_text(" "))
        elif tag.name == "pre":
            self.flush()
            self._builder.preformatted(tag.get_text())
        elif tag.name in _HTML_BLOCK_TAGS:
            self.flush()
            self.walk(tag)
            self.flush()
        else:
            self.walk(tag)
            if tag.name in ("td", "th", "br"):
                self._inline_text.append(" ")


def _parse_pdf(source: str, data: bytes, builder: DocumentBuilder) -> None:
    """PDFs carry no reliable heading structure, so each page becomes a section."""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() for page in reader.pages]
    except (PdfReadError, ValueError) as error:
        raise DocumentLoadError(f"{source}: could not read PDF ({error})") from error
    for number, page_text in enumerate(pages, start=1):
        builder.heading(1, f"Page {number}")
        _parse_plain_text(page_text, builder)
