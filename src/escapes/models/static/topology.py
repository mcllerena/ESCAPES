"""Shared models for power-system network topology."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from pydantic import PositiveInt
from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent

if TYPE_CHECKING:
    from escapes.models.static.bus import ACBus


class Topology(BaseComponent):
    """Base class for components that define network structure."""


class AggregationTopology(Topology):
    """Base class for topological groupings of network components."""

    base_power: Annotated[float, Unit("MVA")] = 100.0
    active_power_base: Annotated[float, Unit("MW")] = 100.0
    reactive_power_base: Annotated[float, Unit("MVAr")] = 100.0


class Area(AggregationTopology):
    """An operating or geographic area containing buses."""

    number: PositiveInt | None = None
    area_switch_id: int | None = None
    peak_active_power: Annotated[float, Unit("pu", base="active_power_base")] = 0.0
    peak_reactive_power: Annotated[float, Unit("pu", base="reactive_power_base")] = 0.0


class AreaInterchange(Topology):
    """Active-power interchange targets and limits for an area."""

    area: Area
    net_interchange: Annotated[float, Unit("MW")] = 0.0
    min_net_interchange: Annotated[float, Unit("MW")] = 0.0
    max_net_interchange: Annotated[float, Unit("MW")] = 0.0


class LoadZone(AggregationTopology):
    """A group of buses used for load or price analysis."""

    number: PositiveInt | None = None
    peak_active_power: Annotated[float, Unit("pu", base="active_power_base")] = 0.0
    peak_reactive_power: Annotated[float, Unit("pu", base="reactive_power_base")] = 0.0


class Arc(Topology):
    """A directed connection between two AC buses."""

    from_bus: ACBus
    to_bus: ACBus
