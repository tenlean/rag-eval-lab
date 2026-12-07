"""Tests for shared file helpers."""

from pathlib import Path

from rag_eval_lab.files import write_atomically


def test_write_atomically_replaces_text_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    path.write_text("old")

    write_atomically(path, "new")

    assert path.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_write_atomically_writes_bytes(tmp_path: Path) -> None:
    path = tmp_path / "out.bin"

    write_atomically(path, b"\x00\x01")

    assert path.read_bytes() == b"\x00\x01"
