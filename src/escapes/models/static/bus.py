"""AC bus model."""

from typing import Annotated

from pydantic import PositiveInt
from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.enums import ACBusTypes
from escapes.models.static.named_tuples import MinMax
from escapes.models.static.topology import Arc, Area, Topology


class DCBus(BaseComponent):
    """A bus in a high-voltage direct-current network."""

    number: PositiveInt
    polarity: str = "0"
    bus_type: int = 0
    name: str
    voltage_limit_group: int = 0
    voltage: Annotated[float | None, Unit("kV")] = None
    ground_electrode_resistance: Annotated[float | None, Unit("ohm")] = None
    dc_link_number: int = 0


class ACBus(Topology):
    """A node in an AC power network."""

    number: PositiveInt
    bus_type: ACBusTypes = ACBusTypes.PQ
    area: int = 1
    voltage_pu: Annotated[float, Unit("pu", base="base_voltage_kv")] = 1.0
    angle_degrees: Annotated[float, Unit("deg")] = 0.0
    base_voltage_kv: Annotated[float | None, Unit("kV")] = None
    min_voltage_pu: Annotated[float | None, Unit("pu", base="base_voltage_kv")] = None
    max_voltage_pu: Annotated[float | None, Unit("pu", base="base_voltage_kv")] = None
    area_name: str | None = None
    area_component: Area | None = None
    shunt_status: bool = False
    shunt_conductance: Annotated[float, Unit("MW")] = 0.0
    shunt_susceptance: Annotated[float, Unit("MVAr")] = 0.0
    substation_number: int | None = None

    @property
    def voltage_limits(self) -> MinMax[float]:
        """Return voltage bounds as a pair."""
        return MinMax(min=self.min_voltage_pu, max=self.max_voltage_pu)


Arc.model_rebuild(_types_namespace={"ACBus": ACBus})
