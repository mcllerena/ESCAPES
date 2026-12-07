"""Power-flow options and program constants."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.branch import Branch, Transformer2W
from escapes.models.static.bus import ACBus
from escapes.models.static.enums import OptionState


class ControllableSeriesCompensator(Branch):
    """A controllable series compensator connected between AC buses."""

    state: str = "L"
    owner: str = "F"
    bypass: str = "D"
    min_reactance: Annotated[float, Unit("%")] = -9999.0
    max_reactance: Annotated[float, Unit("%")] = 9999.0
    initial_reactance: Annotated[float | None, Unit("%")] = None
    control_mode: str = "X"
    specified_value: float | None = None
    measurement_bus: ACBus | None = None
    number_of_stages: int | None = None
    capacity: Annotated[float, Unit("MVA")] = 9999.0


class StaticVARCompensator(BaseComponent):
    """A static reactive compensator attached to an AC bus."""

    bus: ACBus
    group: int
    units: int
    controlled_bus: ACBus | None = None
    slope: Annotated[float | None, Unit("%")] = None
    reactive_generation: Annotated[float | None, Unit("MVAr")] = None
    min_reactive_generation: Annotated[float | None, Unit("MVAr")] = None
    max_reactive_generation: Annotated[float | None, Unit("MVAr")] = None
    control_mode: str = "I"
    state: str = "L"


class TransformerControl(Branch):
    """Complementary voltage and phase-control settings for a transformer."""

    transformer: Transformer2W | None = None
    min_voltage: Annotated[float | None, Unit("pu")] = None
    max_voltage: Annotated[float | None, Unit("pu")] = None
    voltage_control_type: str = "C"
    phase_mode: str = "C"
    min_phase_shift: Annotated[float | None, Unit("deg")] = None
    max_phase_shift: Annotated[float | None, Unit("deg")] = None
    phase_control_type: str = "F"
    specified_value: float | None = None
    measurement_bus: ACBus | None = None
    number_of_taps: int = 99
    curve_id: str | None = None


class PowerFlowOption(BaseComponent):
    """A PWF power-flow execution option and its activation state."""

    option: str
    state: OptionState = OptionState.ACTIVATED
    description: str | None = None


class ProgramConstant(BaseComponent):
    """A DCTE program constant override."""

    mnemonic: str
    value: float
    description: str | None = None
