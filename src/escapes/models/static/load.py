"""Load model."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.branch import ACBranch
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


class SeriesCapacitor(ACBranch):
    """An NTW series-capacitor device between two AC buses."""

    short_term_capacity: Annotated[float | None, Unit("pu", base="base_power")] = None
    from_shunt_status: int = 0
    from_shunt_conductance: Annotated[float, Unit("pu")] = 0.0
    from_shunt_susceptance: Annotated[float, Unit("pu")] = 0.0
    to_shunt_status: int = 0
    to_shunt_conductance: Annotated[float, Unit("pu")] = 0.0
    to_shunt_susceptance: Annotated[float, Unit("pu")] = 0.0
    from_breaker_status: int = 1
    to_breaker_status: int = 1
    owner: int = 0


class LineMutualImpedance(BaseComponent):
    """Mutual impedance between two specified sections of AC lines."""

    line_1_from_bus: ACBus
    line_1_to_bus: ACBus
    line_1_circuit: str
    line_1_start_percent: Annotated[float, Unit("%")]
    line_1_end_percent: Annotated[float, Unit("%")]
    line_2_from_bus: ACBus
    line_2_to_bus: ACBus
    line_2_circuit: str
    line_2_start_percent: Annotated[float, Unit("%")]
    line_2_end_percent: Annotated[float, Unit("%")]
    mutual_resistance: Annotated[float, Unit("pu")]
    mutual_reactance: Annotated[float, Unit("pu")]
