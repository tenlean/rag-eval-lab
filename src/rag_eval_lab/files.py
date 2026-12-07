"""File helpers shared by the stages that write to the index."""

import os
from pathlib import Path


def write_atomically(path: Path, data: str | bytes) -> None:
    """Write to a temporary file, then rename it, so a crash never leaves a half-written file.

    `os.replace` is atomic on the same file system: readers see either the old
    file or the new one, never a mix.
    """
    temporary = path.with_name(path.name + ".tmp")
    if isinstance(data, str):
        temporary.write_text(data, encoding="utf-8")
    else:
        temporary.write_bytes(data)
    os.replace(temporary, path)
