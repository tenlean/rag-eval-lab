# 001: Document parsing libraries

## Context

R1.1 and R1.2 require loading `.md`, `.txt`, `.html` and `.pdf` files and
extracting clean text while keeping headings as structure. Headings matter
because chunking splits on them first (R2.1) and every chunk records its
heading path (R2.2).

## Decision

Every format is parsed into the same shape: a `Document` holding clean text
plus a list of blocks (paragraphs, list items, code blocks), each with the
heading path it sits under and its character offsets. A shared
`DocumentBuilder` does the text layout and offset bookkeeping, so the
per-format parsers only decide what is a heading and what is a block.

| Format | Library | How headings are found |
| :- | :- | :- |
| Markdown | `markdown-it-py` (CommonMark) | `#` and underlined headings from the parsed token stream |
| HTML | `beautifulsoup4` with Python's built-in `html.parser` | `<h1>`–`<h6>` |
| PDF | `pypdf` | None available; each page becomes a section titled "Page N" |
| Text | standard library | None; blank lines separate paragraphs |

Prose has its whitespace collapsed; code and `<pre>` blocks keep their line
breaks and indentation. HTML `script`, `style`, `nav`, `footer`, `noscript`
and `template` elements are dropped as page chrome.

## Alternatives considered

- **Regular expressions for Markdown headings.** Simple, but a `# comment`
  line inside a fenced code block would be treated as a heading.
  `markdown-it-py` is a proper CommonMark parser and is already installed as a
  dependency of Typer's `rich` output.
- **`lxml` as the HTML parser.** Faster, but a compiled dependency. The
  built-in parser is fast enough for a documentation-sized corpus.
- **PyMuPDF for PDFs.** Better text extraction and font-size information that
  could be used to guess headings, but AGPL-licensed, which doesn't fit an
  MIT project.
- **`unstructured` for everything.** One library for all formats, but very
  heavy, and its element model would hide decisions this project wants to be
  able to explain.

## Consequences

- PDF chunks only have a "Page N" heading path, so PDF-heavy corpora get less
  structure. The M3 evaluation corpus should favour Markdown or HTML.
- `pypdf` often loses blank lines between paragraphs, so a PDF page can arrive
  as one long paragraph. The chunker's size-based fallback (R2.1) handles that.
- Files must be UTF-8 (HTML can declare its own encoding). Other files fail
  with a clear error rather than being silently garbled.
