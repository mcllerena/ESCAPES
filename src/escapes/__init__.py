"""Public ESCAPES package API."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from escapes.solvers._acdc import ACDCPowerFlowResult
    from escapes.solvers.nr import ACPFResult
    from escapes.system import PowerFlowCase

__all__ = ["export_results", "load_system"]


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
    system.source_path = path
    elapsed = time.perf_counter() - start_time
    print(f'SUCCESS: File "{path.name}" parsed in {elapsed:.2f} seconds.')
    return system


def export_results(
    system: PowerFlowCase,
    result: ACPFResult | ACDCPowerFlowResult,
    output_path: str | Path | None = None,
) -> Path:
    """Export solved results to an Excel workbook; see ``escapes.exporter``."""
    from escapes.exporter import export_results as _export_results

    return _export_results(system, result, output_path)
