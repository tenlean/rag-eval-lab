"""Tests for turning source files into structured documents (R1.1, R1.2)."""

import pytest
from conftest import FIXTURE_DOCS, make_pdf

from rag_eval_lab.loaders import DocumentBuilder, DocumentLoadError, load_document
from rag_eval_lab.models import Document


def load_fixture(relative_path: str) -> Document:
    return load_document(relative_path, (FIXTURE_DOCS / relative_path).read_bytes())


def block_texts(document: Document) -> list[str]:
    return [document.text[block.start : block.end] for block in document.blocks]


def blocks_with_headings(document: Document) -> list[tuple[tuple[str, ...], str]]:
    return [
        (block.heading_path, document.text[block.start : block.end]) for block in document.blocks
    ]


def test_markdown_keeps_heading_structure() -> None:
    """R1.1, R1.2: Markdown headings become each block's heading path."""
    document = load_fixture("guide.md")

    assert blocks_with_headings(document)[:2] == [
        (
            ("Widget guide",),
            "Widgets are small, reusable parts. See the reference for every option.",
        ),
        (("Widget guide", "Installing"), "Install the widget with pip:"),
    ]
    assert document.blocks[-2].heading_path == ("Widget guide", "Configuring", "Advanced")


def test_markdown_strips_formatting_and_front_matter() -> None:
    """R1.2: emphasis, link targets and YAML front matter are not document text."""
    document = load_fixture("guide.md")

    assert "**" not in document.text
    assert "reference/api.html" not in document.text
    assert "title:" not in document.text


def test_markdown_code_block_is_not_a_heading() -> None:
    """R1.2: a `#` line inside a fenced code block stays code, with line breaks kept."""
    document = load_fixture("guide.md")

    assert "# this comment is code, not a heading\npip install widget" in block_texts(document)
    assert all("this comment" not in heading for b in document.blocks for heading in b.heading_path)


def test_markdown_inline_html_keeps_its_text() -> None:
    document = load_fixture("guide.md")

    assert block_texts(document)[-1] == "Made with care"


def test_plain_text_splits_on_blank_lines() -> None:
    """R1.1: text files become one block per paragraph, with no headings."""
    document = load_fixture("notes.txt")

    assert blocks_with_headings(document) == [
        ((), "Release notes for widget 2.0."),
        ((), "The default timeout is now 30 seconds, up from 10 seconds."),
        ((), "Deprecated options were removed."),
    ]


def test_html_keeps_headings_and_drops_page_chrome() -> None:
    """R1.1, R1.2: HTML headings give structure; scripts, styles, nav and comments are removed."""
    document = load_fixture("reference/api.html")

    assert blocks_with_headings(document)[:2] == [
        (("Widget API",), "The widget API has two calls."),
        (("Widget API", "create"), "Creates a new widget. Returns its ID."),
    ]
    for unwanted in ("color: red", "Home", "internal note", "console.log", "Copyright"):
        assert unwanted not in document.text


def test_html_keeps_preformatted_text_and_splits_list_items() -> None:
    document = load_fixture("reference/api.html")
    texts = block_texts(document)

    assert 'widget.create(name="a")\n    # indented' in texts
    assert texts[3:5] == ["Deletes a widget.", "Cannot be undone."]
    assert "id str" in texts


def test_pdf_pages_become_sections() -> None:
    """R1.1, R1.2: PDFs have no reliable headings, so each page is a section."""
    document = load_document("manual.pdf", make_pdf(["Turn the widget on.", "Turn it off."]))

    assert blocks_with_headings(document) == [
        (("Page 1",), "Turn the widget on."),
        (("Page 2",), "Turn it off."),
    ]


def test_block_offsets_point_into_document_text() -> None:
    """Every block's offsets must slice its exact text out of the document."""
    document = load_fixture("guide.md")

    for block in document.blocks:
        text = document.text[block.start : block.end]
        assert text == text.strip()
        assert text


def test_unsupported_extension_is_rejected() -> None:
    with pytest.raises(DocumentLoadError, match="unsupported file type"):
        load_document("data.csv", b"a,b\n")


def test_invalid_utf8_gives_clear_error() -> None:
    with pytest.raises(DocumentLoadError, match="not valid UTF-8"):
        load_document("bad.txt", b"\xff\xfe\xfa")


def test_corrupt_pdf_gives_clear_error() -> None:
    with pytest.raises(DocumentLoadError, match="could not read PDF"):
        load_document("bad.pdf", b"not a pdf")


def test_preformatted_text_drops_surrounding_blank_lines_but_keeps_indent() -> None:
    builder = DocumentBuilder()
    builder.preformatted("  \n    indented()\n  \n")

    document = builder.build("code.md")

    assert document.text == "    indented()"


MKDOCS_PAGE = b"""# Install

!!! tip "Check first"

    The script may be inspected:

    === "macOS and Linux"

        ```console
        $ curl -LsSf https://astral.sh/uv/install.sh | less
        ```

    === "Windows"

        Use PowerShell.

    Alternatively, download it.

--8<-- "CONTRIBUTING.md"

```text
!!! note
    inside a fence stays as is
```
"""


def test_mkdocs_admonitions_and_tabs_are_read_as_prose() -> None:
    """R1.2: MkDocs bodies are indented 4 spaces, which CommonMark would read as
    code. They must come out as normal paragraphs, with tab labels and titles kept."""
    document = load_document("install.md", MKDOCS_PAGE)
    texts = block_texts(document)

    assert texts[:3] == ["Check first", "The script may be inspected:", "macOS and Linux"]
    assert "$ curl -LsSf https://astral.sh/uv/install.sh | less" in texts
    assert texts[4:7] == ["Windows", "Use PowerShell.", "Alternatively, download it."]
    assert all(block.heading_path == ("Install",) for block in document.blocks)


def test_mkdocs_snippet_includes_are_dropped() -> None:
    assert "--8<--" not in load_document("install.md", MKDOCS_PAGE).text


def test_mkdocs_syntax_inside_fenced_code_is_left_alone() -> None:
    texts = block_texts(load_document("install.md", MKDOCS_PAGE))

    assert texts[-1] == "!!! note\n    inside a fence stays as is"


def test_mkdocs_blocks_inside_a_list_item_stay_in_the_list() -> None:
    """Markers can be indented, e.g. inside a numbered list; their bodies are one level deeper."""
    page = b"""# Uninstall

1. Clean up stored data:

    !!! tip

        Remove cached data first.

    === "Windows"

        ```pwsh-session
        PS> rm uv.exe
        ```

2. Done.
"""
    texts = block_texts(load_document("uninstall.md", page))

    assert texts == [
        "Clean up stored data:",
        "Remove cached data first.",
        "Windows",
        "PS> rm uv.exe",
        "Done.",
    ]


def test_fence_only_closes_on_a_matching_fence_line() -> None:
    """A `~~~^^^` traceback underline inside a backtick fence must not end the fence."""
    page = b"""# Errors

```console
    x = build()
        ~~~~~^^
```

!!! tip

    Install the compiler.
"""
    texts = block_texts(load_document("errors.md", page))

    assert texts[-1] == "Install the compiler."
    assert not any("!!!" in text for text in texts)
