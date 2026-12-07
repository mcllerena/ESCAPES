"""Public ESCAPES package API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from escapes.system import PowerFlowCase

__all__ = ["load_system"]


def load_system(source: str | Path) -> PowerFlowCase:
    """Load a system from a supported input file.

    The parser is selected from the file extension. PWF and NTW are supported.
    """
    path = Path(source)
    suffix = path.suffix.casefold()
    if suffix == ".pwf":
        from escapes.parsers.static.pwf import parse_pwf

        return parse_pwf(path)
    if suffix == ".ntw":
        from escapes.parsers.static.ntw import parse_ntw

        return parse_ntw(path)

    suffix = path.suffix or "<no extension>"
    raise ValueError(
        f"Unsupported system file format {suffix!r}; currently supported: .pwf, .ntw."
    )
