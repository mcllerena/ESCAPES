"""Generator model."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus


class Generator(BaseComponent):
    """An active-power generating unit or aggregated generator group."""

    bus: ACBus
    base_power: Annotated[float, Unit("MVA")] = 100.0
    active_power: Annotated[float, Unit("pu", base="base_power")] = 0.0
    reactive_power: Annotated[float, Unit("pu", base="base_power")] = 0.0
    min_active_power: Annotated[float | None, Unit("pu", base="base_power")] = None
    max_active_power: Annotated[float | None, Unit("pu", base="base_power")] = None
    min_reactive_power: Annotated[float | None, Unit("pu", base="base_power")] = None
    max_reactive_power: Annotated[float | None, Unit("pu", base="base_power")] = None
    total_units: int = 1
    units_in_operation: int = 1
