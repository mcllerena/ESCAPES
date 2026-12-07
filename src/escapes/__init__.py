"""Public ESCAPES package API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from escapes.system import PWFSystem

__all__ = ["load_system"]


def load_system(source: str | Path) -> PWFSystem:
    """Load a system from a supported input file.

    The parser is selected from the file extension. PWF is currently the only
    supported format.
    """
    path = Path(source)
    if path.suffix.casefold() != ".pwf":
        suffix = path.suffix or "<no extension>"
        raise ValueError(
            f"Unsupported system file format {suffix!r}; currently supported: .pwf."
        )

    from escapes.parsers.static.pwf import parse_pwf

    return parse_pwf(path)
