"""Topology reduction and island-reference helpers for AC power flow."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from escapes.models.static import (
    ACBranch,
    ACBus,
    ACBusTypes,
    PhaseShiftingTransformer,
    Transformer2W,
)

ZERO_IMPEDANCE_THRESHOLD_PU = 2.000001e-4


@dataclass(frozen=True, slots=True)
class NetworkReduction:
    """Bus groups and mappings produced by contracting low-impedance branches."""

    buses: tuple[ACBus, ...]
    original_to_reduced: NDArray[np.int64]
    members: tuple[tuple[int, ...], ...]
    representative_indices: tuple[int, ...]
    bus_number_to_reduced_index: dict[int, int]

    def expand_voltage(self, voltage: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """Expand reduced complex bus voltages to the original bus ordering."""
        return voltage[self.original_to_reduced]


def reduce_low_impedance_branches(
    buses: Sequence[ACBus],
    branches: Sequence[ACBranch],
    *,
    threshold_pu: float = ZERO_IMPEDANCE_THRESHOLD_PU,
    controlled_branch_ids: frozenset[UUID] = frozenset(),
) -> NetworkReduction:
    """Contract low-impedance, untapped branches and retain representative buses.

    Transformers are contracted only when their tap and phase shift are neutral;
    controllable transformers with non-neutral settings remain explicit branches.
    """
    if not math.isfinite(threshold_pu) or threshold_pu < 0:
        raise ValueError("threshold_pu must be finite and non-negative")
    bus_tuple = tuple(buses)
    if not bus_tuple:
        raise ValueError("at least one bus is required for network reduction")
    bus_indices = {bus.number: index for index, bus in enumerate(bus_tuple)}
    if len(bus_indices) != len(bus_tuple):
        raise ValueError("bus numbers must be unique for network reduction")

    parent = list(range(len(bus_tuple)))
    degree = [0] * len(bus_tuple)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for branch in branches:
        from_index = bus_indices.get(branch.from_bus.number)
        to_index = bus_indices.get(branch.to_bus.number)
        if from_index is None or to_index is None:
            raise ValueError(f"branch {branch.name!r} references a missing bus")
        degree[from_index] += 1
        degree[to_index] += 1

        impedance = math.hypot(branch.resistance_pu, branch.reactance_pu)
        if not math.isfinite(impedance):
            raise ValueError(f"branch {branch.name!r} has non-finite impedance")
        tap = branch.tap_pu if isinstance(branch, Transformer2W) else 1.0
        phase_shift = (
            branch.phase_shift_degrees
            if isinstance(branch, PhaseShiftingTransformer)
            else 0.0
        )
        if (
            branch.uuid not in controlled_branch_ids
            and impedance <= threshold_pu
            and abs(tap - 1.0) <= 1e-9
            and abs(phase_shift) <= 1e-9
        ):
            union(from_index, to_index)

    grouped: dict[int, list[int]] = {}
    for index in range(len(bus_tuple)):
        grouped.setdefault(find(index), []).append(index)
    members = tuple(tuple(group) for group in grouped.values())
    priority = {
        ACBusTypes.PQ: 0,
        ACBusTypes.PV: 1,
        ACBusTypes.REF: 2,
        ACBusTypes.SLACK: 2,
        ACBusTypes.ISOLATED: -1,
    }

    original_to_reduced = np.empty(len(bus_tuple), dtype=np.int64)
    representative_indices: list[int] = []
    reduced_buses: list[ACBus] = []
    bus_number_to_reduced_index: dict[int, int] = {}
    for reduced_index, group in enumerate(members):
        representative_index = max(
            group,
            key=lambda index: (
                priority[bus_tuple[index].bus_type],
                degree[index],
            ),
        )
        representative_indices.append(representative_index)
        reduced_buses.append(bus_tuple[representative_index])
        for index in group:
            original_to_reduced[index] = reduced_index
            bus_number_to_reduced_index[bus_tuple[index].number] = reduced_index

    return NetworkReduction(
        buses=tuple(reduced_buses),
        original_to_reduced=original_to_reduced,
        members=members,
        representative_indices=tuple(representative_indices),
        bus_number_to_reduced_index=bus_number_to_reduced_index,
    )


def assign_island_reference_buses(
    buses: Sequence[ACBus],
    y_bus: csr_matrix,
    active_generation_pu: NDArray[np.float64],
) -> tuple[ACBusTypes, ...]:
    """Promote one bus to slack in every island without REF or SLACK buses."""
    if y_bus.shape != (len(buses), len(buses)):
        raise ValueError("y_bus dimensions must match the bus count")
    if active_generation_pu.shape != (len(buses),):
        raise ValueError("active_generation_pu dimensions must match the bus count")
    if not np.all(np.isfinite(active_generation_pu)):
        raise ValueError("active_generation_pu must contain only finite values")

    graph = y_bus.copy().tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data = np.ones(graph.nnz, dtype=np.int8)
    island_count, labels = connected_components(graph, directed=False)

    bus_types = [bus.bus_type for bus in buses]
    for island in range(island_count):
        indices = [int(index) for index in np.flatnonzero(labels == island)]
        if any(
            bus_types[index] in (ACBusTypes.REF, ACBusTypes.SLACK) for index in indices
        ):
            continue
        pv_indices = [index for index in indices if bus_types[index] == ACBusTypes.PV]
        candidates = pv_indices or indices
        reference_index = max(
            candidates,
            key=lambda index: (
                active_generation_pu[index],
                -buses[index].number,
            ),
        )
        bus_types[reference_index] = ACBusTypes.SLACK
    return tuple(bus_types)
