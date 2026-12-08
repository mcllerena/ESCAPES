"""Tests for low-impedance network reduction and island references."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from escapes.models.network_reduction import (
    assign_island_reference_buses,
    reduce_low_impedance_branches,
)
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Line,
    PhaseShiftingTransformer,
    Transformer2W,
)


def test_network_reduction_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="threshold_pu"):
        reduce_low_impedance_branches((), (), threshold_pu=float("nan"))
    with pytest.raises(ValueError, match="at least one bus"):
        reduce_low_impedance_branches((), ())
    duplicate_buses = (
        ACBus(name="first", number=1),
        ACBus(name="duplicate", number=1),
    )
    with pytest.raises(ValueError, match="bus numbers must be unique"):
        reduce_low_impedance_branches(duplicate_buses, ())


def test_network_reduction_rejects_missing_bus_and_nonfinite_impedance() -> None:
    first = ACBus(name="first", number=1)
    second = ACBus(name="second", number=2)
    missing = ACBus(name="missing", number=3)
    branch = Line(
        name="missing endpoint",
        from_bus=first,
        to_bus=missing,
        reactance_pu=0.1,
    )
    with pytest.raises(ValueError, match="references a missing bus"):
        reduce_low_impedance_branches((first, second), (branch,))

    branch.to_bus = second
    branch.reactance_pu = float("inf")
    with pytest.raises(ValueError, match="non-finite impedance"):
        reduce_low_impedance_branches((first, second), (branch,))


def test_network_reduction_preserves_controlled_and_non_neutral_transformers() -> None:
    buses = tuple(ACBus(name=f"bus-{number}", number=number) for number in range(1, 6))
    contracted = Line(
        name="contracted",
        from_bus=buses[0],
        to_bus=buses[1],
        reactance_pu=0.0001,
    )
    controlled = Line(
        name="controlled",
        from_bus=buses[1],
        to_bus=buses[2],
        reactance_pu=0.0001,
    )
    tapped = Transformer2W(
        name="tapped",
        from_bus=buses[2],
        to_bus=buses[3],
        reactance_pu=0.0001,
        tap_pu=1.1,
    )
    phase_shifted = PhaseShiftingTransformer(
        name="phase shifted",
        from_bus=buses[3],
        to_bus=buses[4],
        reactance_pu=0.0001,
        phase_shift_degrees=5.0,
    )

    reduced = reduce_low_impedance_branches(
        buses,
        (contracted, controlled, tapped, phase_shifted),
        controlled_branch_ids=frozenset({controlled.uuid}),
    )

    assert reduced.members == ((0, 1), (2,), (3,), (4,))
    assert reduced.bus_number_to_reduced_index == {1: 0, 2: 0, 3: 1, 4: 2, 5: 3}
    expanded = reduced.expand_voltage(
        np.array([1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j])
    )
    assert expanded.tolist() == [
        1 + 0j,
        1 + 0j,
        2 + 0j,
        3 + 0j,
        4 + 0j,
    ]


def test_island_reference_assignment_validates_shapes_and_promotes_generation() -> None:
    buses = (
        ACBus(name="first", number=1, bus_type=ACBusTypes.PV),
        ACBus(name="second", number=2, bus_type=ACBusTypes.PV),
    )
    y_bus = csr_matrix([[1.0, -1.0], [-1.0, 1.0]])
    generation = np.array([0.1, 0.2], dtype=np.float64)

    assigned = assign_island_reference_buses(buses, y_bus, generation)

    assert assigned == (ACBusTypes.PV, ACBusTypes.SLACK)
    with pytest.raises(ValueError, match="y_bus dimensions"):
        assign_island_reference_buses(buses, csr_matrix((1, 1)), generation)
    with pytest.raises(ValueError, match="active_generation_pu dimensions"):
        assign_island_reference_buses(buses, y_bus, np.array([0.1]))
    with pytest.raises(ValueError, match="only finite values"):
        assign_island_reference_buses(buses, y_bus, np.array([0.1, np.inf]))
