"""Reusable console output for power-system solver results."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Callable, Literal, Protocol, TextIO

import pandas as pd

from escapes.models.static.enums import ACBusTypes


class IterationMetrics(Protocol):
    """Iteration values required by the common history printer."""

    @property
    def iteration(self) -> int: ...

    @property
    def max_active_mismatch_pu(self) -> float: ...

    @property
    def max_reactive_mismatch_pu(self) -> float: ...

    @property
    def residual_inf_pu(self) -> float: ...

    @property
    def residual_l2_pu(self) -> float: ...

    @property
    def max_angle_step_degrees(self) -> float: ...

    @property
    def max_voltage_step_pu(self) -> float: ...


class BusPowerFlowMetrics(Protocol):
    """Solved bus values used by the bus-results dataframe."""

    @property
    def number(self) -> int: ...

    @property
    def name(self) -> str: ...

    @property
    def bus_type(self) -> ACBusTypes: ...

    @property
    def voltage_magnitude_pu(self) -> float: ...

    @property
    def voltage_angle_degrees(self) -> float: ...

    @property
    def active_power_injection_pu(self) -> float: ...

    @property
    def reactive_power_injection_pu(self) -> float: ...


class BusMismatchMetrics(Protocol):
    """Per-bus mismatch values used by the converged-solution summary."""

    @property
    def number(self) -> int: ...

    @property
    def name(self) -> str: ...

    @property
    def active_mismatch_pu(self) -> float | None: ...

    @property
    def reactive_mismatch_pu(self) -> float | None: ...


class GeneratorPowerFlowMetrics(Protocol):
    """Solved generator values used by the generator-results dataframe."""

    @property
    def name(self) -> str: ...

    @property
    def bus_number(self) -> int: ...

    @property
    def active_power_pu(self) -> float | None: ...

    @property
    def reactive_power_pu(self) -> float | None: ...

    @property
    def output_resolved(self) -> bool: ...


class BranchPowerFlowMetrics(Protocol):
    """Solved branch values used by line and transformer dataframes."""

    @property
    def name(self) -> str: ...

    @property
    def circuit(self) -> str: ...

    @property
    def from_bus(self) -> int: ...

    @property
    def to_bus(self) -> int: ...

    @property
    def active_power_from_pu(self) -> float: ...

    @property
    def reactive_power_from_pu(self) -> float: ...

    @property
    def active_power_to_pu(self) -> float: ...

    @property
    def reactive_power_to_pu(self) -> float: ...

    @property
    def tap_pu(self) -> float | None: ...

    @property
    def phase_shift_degrees(self) -> float | None: ...


_ITERATION_HEADERS = (
    "Iter",
    "max |dP| MW",
    "max |dQ| MVAr",
    "||r||inf p.u.",
    "||r||2 p.u.",
    "max |dtheta| deg",
    "max |dV| p.u.",
)
# Fixed widths let rows be printed as soon as each iteration finishes.
_ITERATION_WIDTHS = (4, 13, 13, 14, 14, 16, 13)


class IterationTablePrinter:
    """Print an iteration table header once and then one row per iteration."""

    def __init__(
        self,
        *,
        solver_name: str,
        base_power_mva: float,
        file: TextIO | None = None,
    ) -> None:
        if base_power_mva <= 0:
            raise ValueError("base_power_mva must be positive")
        self._title = f"{solver_name} iterations"
        self._base_power_mva = base_power_mva
        self._file = file
        self._started = False

    def start(self) -> None:
        """Print the table title and column headers."""
        print(f"\n{self._title}", file=self._file)
        print(self._border("-"), file=self._file)
        print(self._render(_ITERATION_HEADERS), file=self._file)
        print(self._border("="), file=self._file, flush=True)
        self._started = True

    def row(self, metrics: IterationMetrics) -> None:
        """Print one iteration row immediately."""
        if not self._started:
            self.start()
        cells = (
            str(metrics.iteration),
            f"{metrics.max_active_mismatch_pu * self._base_power_mva:.6f}",
            f"{metrics.max_reactive_mismatch_pu * self._base_power_mva:.6f}",
            f"{metrics.residual_inf_pu:.8e}",
            f"{metrics.residual_l2_pu:.8e}",
            f"{metrics.max_angle_step_degrees:.8f}",
            f"{metrics.max_voltage_step_pu:.8f}",
        )
        print(self._render(cells), file=self._file)
        print(self._border("-"), file=self._file, flush=True)

    @staticmethod
    def _border(character: str) -> str:
        return (
            "+" + "+".join(character * (width + 2) for width in _ITERATION_WIDTHS) + "+"
        )

    @staticmethod
    def _render(cells: Sequence[str]) -> str:
        return (
            "|"
            + "|".join(
                f" {cell:>{width}} "
                for cell, width in zip(cells, _ITERATION_WIDTHS, strict=True)
            )
            + "|"
        )


def print_iteration_history(
    iterations: Iterable[IterationMetrics],
    *,
    solver_name: str,
    base_power_mva: float,
    file: TextIO | None = None,
) -> None:
    """Print iteration mismatches, residual norms, and state corrections."""
    printer = IterationTablePrinter(
        solver_name=solver_name, base_power_mva=base_power_mva, file=file
    )
    printer.start()
    for row in iterations:
        printer.row(row)


def print_maximum_bus_mismatches(
    buses: Iterable[BusMismatchMetrics],
    *,
    base_power_mva: float,
    file: TextIO | None = None,
) -> None:
    """Print the maximum active and reactive mismatch bus(es) and magnitudes."""
    if base_power_mva <= 0:
        raise ValueError("base_power_mva must be positive")

    bus_rows = tuple(buses)
    _print_maximum_bus_mismatch(
        bus_rows,
        mismatch=lambda bus: bus.active_mismatch_pu,
        label="Maximum |dP| mismatch",
        unit="MW",
        base_power_mva=base_power_mva,
        file=file,
    )
    _print_maximum_bus_mismatch(
        bus_rows,
        mismatch=lambda bus: bus.reactive_mismatch_pu,
        label="Maximum |dQ| mismatch",
        unit="MVAr",
        base_power_mva=base_power_mva,
        file=file,
    )


def _print_maximum_bus_mismatch(
    buses: Iterable[BusMismatchMetrics],
    *,
    mismatch: Callable[[BusMismatchMetrics], float | None],
    label: str,
    unit: str,
    base_power_mva: float,
    file: TextIO | None,
) -> None:
    values = [
        (bus, abs(value)) for bus in buses if (value := mismatch(bus)) is not None
    ]
    if not values:
        print(f"{label}: no applicable buses", file=file)
        return

    maximum = max(value for _, value in values)
    leaders = [
        (bus, value)
        for bus, value in values
        if math.isclose(value, maximum, rel_tol=1e-9, abs_tol=1e-12)
    ]
    entries = "; ".join(
        f"bus {bus.number} ({bus.name}) = {value * base_power_mva:.6f} {unit}"
        for bus, value in leaders
    )
    print(f"{label}: {entries}", file=file)


def get_bus_results(
    buses: Iterable[BusPowerFlowMetrics],
    *,
    base_power_mva: float,
) -> pd.DataFrame:
    """Return solved bus states and net active/reactive injections."""
    if base_power_mva <= 0:
        raise ValueError("base_power_mva must be positive")

    bus_type_names = {
        ACBusTypes.PQ: "PQ",
        ACBusTypes.PV: "PV",
        ACBusTypes.REF: "Slack",
        ACBusTypes.SLACK: "Slack",
        ACBusTypes.ISOLATED: "Isolated",
    }
    columns = (
        "Bus",
        "Name",
        "Type",
        "V (p.u.)",
        "Angle (deg)",
        "P inj (MW)",
        "Q inj (MVAr)",
    )
    rows = [
        {
            "Bus": bus.number,
            "Name": bus.name,
            "Type": bus_type_names[bus.bus_type],
            "V (p.u.)": bus.voltage_magnitude_pu,
            "Angle (deg)": bus.voltage_angle_degrees,
            "P inj (MW)": bus.active_power_injection_pu * base_power_mva,
            "Q inj (MVAr)": bus.reactive_power_injection_pu * base_power_mva,
        }
        for bus in sorted(buses, key=lambda item: item.number)
    ]
    return pd.DataFrame.from_records(
        rows,
        columns=columns,
    )


def get_gen_results(
    generators: Iterable[GeneratorPowerFlowMetrics],
    *,
    base_power_mva: float,
) -> pd.DataFrame:
    """Return generator outputs where the solved bus injection is attributable."""
    if base_power_mva <= 0:
        raise ValueError("base_power_mva must be positive")

    rows = [
        {
            "Generator": generator.name,
            "Bus": generator.bus_number,
            "P output (MW)": (
                generator.active_power_pu * base_power_mva
                if generator.active_power_pu is not None
                else None
            ),
            "Q output (MVAr)": (
                generator.reactive_power_pu * base_power_mva
                if generator.reactive_power_pu is not None
                else None
            ),
            "Output resolved": generator.output_resolved,
        }
        for generator in sorted(
            generators, key=lambda item: (item.bus_number, item.name)
        )
    ]
    return pd.DataFrame.from_records(
        rows,
        columns=(
            "Generator",
            "Bus",
            "P output (MW)",
            "Q output (MVAr)",
            "Output resolved",
        ),
    )


def get_line_results(
    lines: Iterable[BranchPowerFlowMetrics],
    *,
    base_power_mva: float,
) -> pd.DataFrame:
    """Return solved line terminal flows and losses."""
    return _get_branch_results(lines, base_power_mva=base_power_mva, name="Line")


def get_transformer_results(
    transformers: Iterable[BranchPowerFlowMetrics],
    *,
    base_power_mva: float,
) -> pd.DataFrame:
    """Return solved transformer terminal flows, losses, taps, and phase shifts."""
    return _get_branch_results(
        transformers,
        base_power_mva=base_power_mva,
        name="Transformer2W",
        include_transformer_controls=True,
    )


def _get_branch_results(
    branches: Iterable[BranchPowerFlowMetrics],
    *,
    base_power_mva: float,
    name: str,
    include_transformer_controls: bool = False,
) -> pd.DataFrame:
    if base_power_mva <= 0:
        raise ValueError("base_power_mva must be positive")

    columns = [
        name,
        "Circuit",
        "From bus",
        "To bus",
        "P from (MW)",
        "Q from (MVAr)",
        "P to (MW)",
        "Q to (MVAr)",
        "P loss (MW)",
        "Q loss (MVAr)",
    ]
    if include_transformer_controls:
        columns.extend(("Tap (p.u.)", "Phase shift (deg)"))

    rows = []
    for branch in sorted(
        branches,
        key=lambda item: (item.from_bus, item.to_bus, item.circuit, item.name),
    ):
        active_from = branch.active_power_from_pu * base_power_mva
        reactive_from = branch.reactive_power_from_pu * base_power_mva
        active_to = branch.active_power_to_pu * base_power_mva
        reactive_to = branch.reactive_power_to_pu * base_power_mva
        row = {
            name: branch.name,
            "Circuit": branch.circuit,
            "From bus": branch.from_bus,
            "To bus": branch.to_bus,
            "P from (MW)": active_from,
            "Q from (MVAr)": reactive_from,
            "P to (MW)": active_to,
            "Q to (MVAr)": reactive_to,
            "P loss (MW)": active_from + active_to,
            "Q loss (MVAr)": reactive_from + reactive_to,
        }
        if include_transformer_controls:
            row["Tap (p.u.)"] = branch.tap_pu
            row["Phase shift (deg)"] = branch.phase_shift_degrees
        rows.append(row)
    return pd.DataFrame.from_records(rows, columns=columns)


def _print_ascii_table(
    title: str,
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
    *,
    alignments: Sequence[Literal["left", "right"]],
    file: TextIO | None,
) -> None:
    if len(headers) != len(alignments):
        raise ValueError("each table column must have one alignment")
    materialized_rows = [tuple(row) for row in rows]
    if any(len(row) != len(headers) for row in materialized_rows):
        raise ValueError("table rows must match the number of headers")

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in materialized_rows))
        if materialized_rows
        else len(header)
        for index, header in enumerate(headers)
    ]

    def border(character: str) -> str:
        return "+" + "+".join(character * (width + 2) for width in widths) + "+"

    def render_row(cells: Sequence[str]) -> str:
        rendered = []
        for cell, width, alignment in zip(cells, widths, alignments):
            value = f"{cell:<{width}}" if alignment == "left" else f"{cell:>{width}}"
            rendered.append(f" {value} ")
        return "|" + "|".join(rendered) + "|"

    print(f"\n{title}", file=file)
    print(border("-"), file=file)
    print(render_row(headers), file=file)
    print(border("="), file=file)
    for row in materialized_rows:
        print(render_row(row), file=file)
        print(border("-"), file=file)
