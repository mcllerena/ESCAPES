"""AC bus model."""

from typing import Annotated

from pydantic import PositiveInt
from r2x_core.units import Unit

from escapes.models.static.enums import ACBusTypes
from escapes.models.static.named_tuples import MinMax
from escapes.models.static.topology import Arc, Topology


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

    @property
    def voltage_limits(self) -> MinMax[float]:
        """Return voltage bounds as a pair."""
        return MinMax(min=self.min_voltage_pu, max=self.max_voltage_pu)


Arc.model_rebuild(_types_namespace={"ACBus": ACBus})
