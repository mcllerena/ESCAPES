"""Tests for static topology models."""

import pytest
from pydantic import ValidationError

from escapes.models.static import (
    ACBranch,
    ACBus,
    Arc,
    Area,
    BaseComponent,
    Branch,
    Line,
    LoadZone,
    LTCTransformer,
    PhaseShiftingTransformer,
    Topology,
    Transformer2W,
)


def test_ac_bus_and_branch_use_shared_topology_models() -> None:
    bus_1 = ACBus(name="bus-1", number=1)
    bus_2 = ACBus(name="bus-2", number=2)
    branch = Branch(name="branch-1", from_bus=bus_1, to_bus=bus_2)

    assert isinstance(bus_1, Topology)
    assert isinstance(branch, Arc)
    assert branch.from_bus is bus_1
    assert branch.to_bus is bus_2


def test_base_component_preserves_non_numeric_unit_display_values() -> None:
    value = "unknown pu"

    assert BaseComponent._round_unit_display(value) == value


def test_branch_rejects_numeric_bus_ids() -> None:
    bus = ACBus(name="bus-2", number=2)

    with pytest.raises(ValidationError):
        Branch(name="invalid-branch", from_bus=1, to_bus=bus)


def test_line_and_transformer_share_ac_branch_parameters() -> None:
    from_bus = ACBus(name="bus-1", number=1)
    to_bus = ACBus(name="bus-2", number=2)
    line = Line(name="line-1", from_bus=from_bus, to_bus=to_bus, resistance_pu=0.01)
    transformer = Transformer2W(
        name="transformer-1",
        from_bus=from_bus,
        to_bus=to_bus,
        resistance_pu=0.02,
        tap_pu=0.95,
    )

    assert isinstance(line, ACBranch)
    assert isinstance(transformer, ACBranch)
    assert line.resistance_pu == 0.01
    assert transformer.tap_pu == 0.95


def test_transformer_specific_properties_live_on_specialized_types() -> None:
    from_bus = ACBus(name="bus-1", number=1)
    to_bus = ACBus(name="bus-2", number=2)
    phase_shifter = PhaseShiftingTransformer(
        name="pst-1",
        from_bus=from_bus,
        to_bus=to_bus,
        phase_shift_degrees=5.0,
    )
    ltc = LTCTransformer(
        name="ltc-1",
        from_bus=from_bus,
        to_bus=to_bus,
        min_tap_pu=0.9,
        max_tap_pu=1.1,
        number_of_taps=33,
        controlled_bus=from_bus,
    )

    assert phase_shifter.phase_shift_degrees == 5.0
    assert ltc.tap_limits.min == 0.9
    assert ltc.tap_limits.max == 1.1
    assert ltc.number_of_taps == 33
    assert ltc.controlled_bus is from_bus
    assert "phase_shift_degrees" not in Transformer2W.model_fields
    assert "min_tap_pu" not in Transformer2W.model_fields
    assert "max_tap_pu" not in Transformer2W.model_fields
    assert "number_of_taps" not in Transformer2W.model_fields
    assert "controlled_bus" not in Transformer2W.model_fields
    assert "min_tap_pu" not in PhaseShiftingTransformer.model_fields
    assert "phase_shift_degrees" not in LTCTransformer.model_fields


def test_aggregation_topologies_have_named_ids_and_unit_aware_peaks() -> None:
    area = Area(name="area-1", number=1, peak_active_power=100.0)
    zone = LoadZone(name="zone-1", number=2, peak_reactive_power=25.0)

    assert area.peak_active_power == 100.0
    assert zone.peak_reactive_power == 25.0


@pytest.mark.parametrize("number", [0, -1])
def test_ac_bus_requires_a_positive_number(number: int) -> None:
    with pytest.raises(ValidationError):
        ACBus(name="invalid-bus", number=number)
