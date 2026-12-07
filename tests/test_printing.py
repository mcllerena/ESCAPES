"""Tests for public result reporting helpers."""

from io import StringIO

import pytest

from escapes.models.static import ACBusTypes
from escapes.printing import (
    _print_ascii_table,
    get_bus_results,
    get_gen_results,
    get_line_results,
    get_transformer_results,
    print_iteration_history,
    print_maximum_bus_mismatches,
)
from escapes.solvers import ACBusPowerFlowResult


def test_result_printers_reject_nonpositive_power_bases() -> None:
    with pytest.raises(ValueError, match="base_power_mva"):
        print_iteration_history([], solver_name="NR", base_power_mva=0)
    with pytest.raises(ValueError, match="base_power_mva"):
        print_maximum_bus_mismatches([], base_power_mva=0)
    with pytest.raises(ValueError, match="base_power_mva"):
        get_bus_results([], base_power_mva=0)
    with pytest.raises(ValueError, match="base_power_mva"):
        get_gen_results([], base_power_mva=0)
    with pytest.raises(ValueError, match="base_power_mva"):
        get_line_results([], base_power_mva=0)
    with pytest.raises(ValueError, match="base_power_mva"):
        get_transformer_results([], base_power_mva=0)


def test_mismatch_summary_lists_tied_buses_and_missing_mismatch_types() -> None:
    output = StringIO()
    buses = (
        ACBusPowerFlowResult(
            number=1,
            name="Bus 1",
            bus_type=ACBusTypes.REF,
            voltage_magnitude_pu=1.0,
            voltage_angle_degrees=0.0,
            active_power_injection_pu=0.0,
            reactive_power_injection_pu=0.0,
            active_mismatch_pu=0.01,
            reactive_mismatch_pu=None,
        ),
        ACBusPowerFlowResult(
            number=2,
            name="Bus 2",
            bus_type=ACBusTypes.PQ,
            voltage_magnitude_pu=1.0,
            voltage_angle_degrees=0.0,
            active_power_injection_pu=0.0,
            reactive_power_injection_pu=0.0,
            active_mismatch_pu=-0.01,
            reactive_mismatch_pu=None,
        ),
    )

    print_maximum_bus_mismatches(buses, base_power_mva=100.0, file=output)

    rendered = output.getvalue()
    assert "bus 1 (Bus 1) = 1.000000 MW" in rendered
    assert "bus 2 (Bus 2) = 1.000000 MW" in rendered
    assert "Maximum |dQ| mismatch: no applicable buses" in rendered


def test_ascii_table_validates_shapes_and_supports_empty_rows() -> None:
    output = StringIO()
    with pytest.raises(ValueError, match="one alignment"):
        _print_ascii_table(
            "Title",
            ("Column",),
            (),
            alignments=(),
            file=output,
        )
    with pytest.raises(ValueError, match="match the number"):
        _print_ascii_table(
            "Title",
            ("Column",),
            (("value", "extra"),),
            alignments=("left",),
            file=output,
        )

    _print_ascii_table(
        "Empty",
        ("Column",),
        (),
        alignments=("left",),
        file=output,
    )
    assert "Empty" in output.getvalue()
    assert "| Column |" in output.getvalue()
