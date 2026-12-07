"""AC branch, line, and transformer models."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.bus import ACBus
from escapes.models.static.topology import Arc


class Branch(Arc):
    """A two-terminal branch connecting AC buses."""

    from_bus: ACBus
    to_bus: ACBus
    circuit: str = "1"


class ACBranch(Branch):
    """Electrical parameters shared by AC lines and transformers."""

    resistance_pu: Annotated[float, Unit("pu")] = 0.0
    reactance_pu: Annotated[float, Unit("pu")] = 0.0
    susceptance_mvar: Annotated[float, Unit("MVAr")] = 0.0
    normal_capacity_mva: Annotated[float | None, Unit("MVA")] = None
    emergency_capacity_mva: Annotated[float | None, Unit("MVA")] = None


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
