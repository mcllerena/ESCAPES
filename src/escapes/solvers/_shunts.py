"""Placement of switched-shunt reactive injections on AC buses."""

from collections.abc import Mapping
from uuid import UUID

from escapes.models.static import Line, SeriesCapacitor, Transformer2W
from escapes.models.static.shunt import SwitchedShunt
from escapes.system import PowerFlowCase


def switched_shunt_injections(
    system: PowerFlowCase,
    reactive_by_shunt: Mapping[UUID, float] | None = None,
) -> dict[int, float]:
    """Return switched-shunt MVAr at 1 p.u. voltage, keyed by connection bus.

    Bus shunts connect at their bus. Line shunts connect at their extremity
    bus and are energized only while their circuit is in service.
    """
    circuits: dict[tuple[int, int, str], bool] = {}
    for component_type in (Line, SeriesCapacitor, Transformer2W):
        for branch in system.get_components(component_type):
            key = _circuit_key(
                branch.from_bus.number, branch.to_bus.number, branch.circuit
            )
            circuits[key] = circuits.get(key, False) or branch.available

    injections: dict[int, float] = {}
    for shunt in system.get_components(SwitchedShunt):
        if not shunt.available:
            continue
        bus = shunt.from_bus
        if shunt.to_bus is not None:
            key = _circuit_key(
                shunt.from_bus.number, shunt.to_bus.number, shunt.circuit
            )
            if not circuits.get(key, False):
                continue
            bus = shunt.extremity_bus or shunt.from_bus
        if not bus.available:
            continue
        reactive_mvar = (
            reactive_by_shunt.get(shunt.uuid, shunt.initial_reactive_injection)
            if reactive_by_shunt is not None
            else shunt.initial_reactive_injection
        )
        injections[bus.number] = injections.get(bus.number, 0.0) + reactive_mvar
    return injections


def _circuit_key(from_bus: int, to_bus: int, circuit: str) -> tuple[int, int, str]:
    return (min(from_bus, to_bus), max(from_bus, to_bus), circuit.strip() or "1")
