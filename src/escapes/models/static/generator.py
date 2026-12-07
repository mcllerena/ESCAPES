"""Generator model."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus
from escapes.models.static.named_tuples import MinMax


class Generator(BaseComponent):
    """An active-power generating unit or aggregated generator group."""

    bus: ACBus
    base_power: Annotated[float, Unit("MVA")] = 100.0
    active_power_base: Annotated[float, Unit("MW")] = 100.0
    reactive_power_base: Annotated[float, Unit("MVAr")] = 100.0
    active_power: Annotated[float, Unit("pu", base="active_power_base")] = 0.0
    reactive_power: Annotated[float, Unit("pu", base="reactive_power_base")] = 0.0
    min_active_power: Annotated[float | None, Unit("pu", base="active_power_base")] = (
        None
    )
    max_active_power: Annotated[float | None, Unit("pu", base="active_power_base")] = (
        None
    )
    min_reactive_power: Annotated[
        float | None, Unit("pu", base="reactive_power_base")
    ] = None
    max_reactive_power: Annotated[
        float | None, Unit("pu", base="reactive_power_base")
    ] = None
    participation_factor_percent: Annotated[float | None, Unit("%")] = None
    remote_control_participation_factor_percent: Annotated[float | None, Unit("%")] = (
        None
    )
    nominal_power_factor: float | None = None
    armature_service_factor_percent: Annotated[float | None, Unit("%")] = None
    rotor_service_factor_percent: Annotated[float | None, Unit("%")] = None
    load_angle_degrees: Annotated[float | None, Unit("deg")] = None
    machine_reactance_percent: Annotated[float | None, Unit("%")] = None
    nominal_apparent_power: Annotated[float | None, Unit("MVA")] = None
    total_units: int = 1
    units_in_operation: int = 1

    @property
    def active_power_limits(self) -> MinMax[float]:
        """Return active-power bounds as a pair."""
        return MinMax(min=self.min_active_power, max=self.max_active_power)

    @property
    def reactive_power_limits(self) -> MinMax[float]:
        """Return reactive-power bounds as a pair."""
        return MinMax(min=self.min_reactive_power, max=self.max_reactive_power)
