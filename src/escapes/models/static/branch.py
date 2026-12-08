"""AC branch, line, and transformer models."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, PositiveInt, model_validator
from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus, DCBus
from escapes.models.static.converter import ConverterControl, ConverterStation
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


class PhaseShiftingTransformer(Transformer2W):
    """A transformer whose phase angle is used to control power flow."""

    phase_shift_degrees: Annotated[float, Unit("deg")]


class LTCTransformer(Transformer2W):
    """A transformer classified as an LTC, with optional tap limits and control."""

    min_tap_pu: Annotated[float | None, Unit("pu")] = None
    max_tap_pu: Annotated[float | None, Unit("pu")] = None
    number_of_taps: int | None = None
    controlled_bus: ACBus | None = None

    @property
    def tap_limits(self) -> MinMax[float]:
        """Return transformer tap bounds as a pair."""
        return MinMax(min=self.min_tap_pu, max=self.max_tap_pu)


class DCLineData(BaseComponent):
    """Nominal operating data shared by the DC lines of a link."""

    number: PositiveInt
    voltage: Annotated[float | None, Unit("kV")] = None
    power_base: Annotated[float | None, Unit("MW")] = None
    himvar_mode: str = "N"
    state: str = "L"


class NTWConverterTerminalData(BaseModel):
    """Converter-terminal fields stored in an NTW DCLINK record."""

    ac_bus: ACBus
    number_of_converters: PositiveInt
    converter_angle_degrees: Annotated[float, Unit("deg")]
    min_converter_angle_degrees: Annotated[float, Unit("deg")]
    transformer_resistance_pu: Annotated[float, Unit("pu")]
    transformer_reactance_ohm: Annotated[float, Unit("ohm")]
    base_voltage_kv: Annotated[float, Unit("kV")]
    transformer_ratio: float
    tap_pu: Annotated[float, Unit("pu")]
    max_tap_pu: Annotated[float, Unit("pu")]
    min_tap_pu: Annotated[float, Unit("pu")]
    tap_step_pu: Annotated[float, Unit("pu")]
    commutation_capacitor_reactance_ohm: Annotated[float, Unit("ohm")]


class NTWDCLinkData(BaseModel):
    """NTW DCLINK header and its rectifier and inverter terminal records."""

    area_number: int
    zone_number: int
    control_type: int
    control_set_value: float
    voltage_setpoint_kv: Annotated[float, Unit("kV")]
    min_commutation_voltage_kv: Annotated[float, Unit("kV")]
    current_margin_a: Annotated[float, Unit("A")]
    nominal_voltage_kv: Annotated[float, Unit("kV")]
    pole_name: str
    rectifier: NTWConverterTerminalData
    inverter: NTWConverterTerminalData


class TwoTerminalLCCLine(BaseComponent):
    """A two-terminal DC line with its LCC converter and control equipment."""

    from_bus: DCBus | None = None
    to_bus: DCBus | None = None
    circuit: str = "1"
    resistance: Annotated[float, Unit("ohm")]
    inductance: Annotated[float, Unit("mH")] = 0.0
    capacity: Annotated[float, Unit("MW")] = 9999.0
    line_data: DCLineData | None = None
    rectifier: ConverterStation | None = None
    inverter: ConverterStation | None = None
    rectifier_control: ConverterControl | None = None
    inverter_control: ConverterControl | None = None
    ntw_dclink: NTWDCLinkData | None = None

    @model_validator(mode="after")
    def validate_terminal_data(self) -> TwoTerminalLCCLine:
        """Require either the PWF DC-bus pair or NTW terminal records."""
        if (self.from_bus is None) != (self.to_bus is None):
            raise ValueError("from_bus and to_bus must both be provided or omitted")
        if self.from_bus is None and self.ntw_dclink is None:
            raise ValueError(
                "DC bus endpoints or NTW DCLINK terminal records are required"
            )
        return self
