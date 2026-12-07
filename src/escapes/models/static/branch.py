"""AC branch, line, and transformer models."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.bus import ACBus
from escapes.models.static.named_tuples import MinMax
from escapes.models.static.topology import Arc


class Branch(Arc):
    """A two-terminal branch connecting AC buses."""

    from_bus: ACBus
    to_bus: ACBus
    circuit: str = "1"


class ACBranch(Branch):
    """Electrical parameters shared by AC lines and transformers."""

    base_power: Annotated[float, Unit("MVA")] = 100.0
    susceptance_base: Annotated[float, Unit("MVAr")] = 100.0
    resistance_pu: Annotated[float, Unit("pu")] = 0.0
    reactance_pu: Annotated[float, Unit("pu")] = 0.0
    susceptance: Annotated[float, Unit("pu", base="susceptance_base")] = 0.0
    normal_capacity: Annotated[float | None, Unit("pu", base="base_power")] = None
    emergency_capacity: Annotated[float | None, Unit("pu", base="base_power")] = None


class Line(ACBranch):
    """An AC transmission line."""


class Transformer2W(ACBranch):
    """A two-winding transformer represented by a PWF branch record."""

    tap_pu: Annotated[float, Unit("pu")] = 1.0
    phase_shift_degrees: Annotated[float, Unit("deg")] = 0.0
    tap_minimum_pu: Annotated[float | None, Unit("pu")] = None
    tap_maximum_pu: Annotated[float | None, Unit("pu")] = None
    number_of_taps: int | None = None
    controlled_bus: ACBus | None = None

    @property
    def tap_limits(self) -> MinMax[float]:
        """Return transformer tap bounds as a pair."""
        return MinMax(min=self.tap_minimum_pu, max=self.tap_maximum_pu)
