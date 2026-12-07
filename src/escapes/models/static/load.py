"""Load model."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus


class Load(BaseComponent):
    """An active and reactive demand connected to an AC bus."""

    bus: ACBus
    base_power: Annotated[float, Unit("MVA")] = 100.0
    active_power_base: Annotated[float, Unit("MW")] = 100.0
    reactive_power_base: Annotated[float, Unit("MVAr")] = 100.0
    active_power: Annotated[float, Unit("pu", base="active_power_base")] = 0.0
    reactive_power: Annotated[float, Unit("pu", base="reactive_power_base")] = 0.0
    group: int | str | None = None
    total_units: int = 1
    units_in_operation: int = 1
