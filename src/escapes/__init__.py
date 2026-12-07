"""Public ESCAPES package API."""

from __future__ import annotations

import time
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
    start_time = time.perf_counter()
    if suffix == ".pwf":
        from escapes.parsers.static.pwf import parse_pwf

        system = parse_pwf(path)
    elif suffix == ".ntw":
        from escapes.parsers.static.ntw import parse_ntw

        system = parse_ntw(path)
    else:
        suffix = path.suffix or "<no extension>"
        raise ValueError(
            f"Unsupported system file format {suffix!r}; "
            "currently supported: .pwf, .ntw."
        )
    elapsed = time.perf_counter() - start_time
    print(f'SUCCESS: File "{path.name}" parsed in {elapsed:.2f} seconds.')
    return system
