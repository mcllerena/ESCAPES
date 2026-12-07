"""Switched-shunt models."""

from typing import Annotated

from pydantic import Field
from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus


class ShuntBank(BaseComponent):
    """A discrete bank belonging to a switched-shunt controller."""

    name: str = "shunt-bank"
    bank_number: int
    operation: str = "A"
    state: str = "L"
    total_units: int = 1
    units_in_operation: int | None = 1
    reactive_power_per_unit: Annotated[float, Unit("MVAr")]
    mode: str | None = None
    zero_sequence_impedance_pu: Annotated[float | None, Unit("pu")] = None


class BusShuntBank(ShuntBank):
    """A discrete switched-shunt bank connected to a bus."""


class LineShuntBank(ShuntBank):
    """A discrete switched-shunt bank connected to a line."""


class SwitchedShunt(BaseComponent):
    """A bus- or line-connected switched-shunt controller and its banks."""

    from_bus: ACBus
    to_bus: ACBus | None = None
    circuit: str = "1"
    control_mode: str
    min_voltage: Annotated[float | None, Unit("pu")] = None
    max_voltage: Annotated[float | None, Unit("pu")] = None
    controlled_bus: ACBus | None = None
    initial_reactive_injection: Annotated[float, Unit("MVAr")] = 0.0
    control_type: str | None = None
    clear_dbar_data: str | None = None
    extremity_bus: ACBus | None = None
    banks: list[ShuntBank] = Field(default_factory=list)
