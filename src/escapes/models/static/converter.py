"""Line-commutated converter station and control models."""

from typing import Annotated

from pydantic import PositiveInt
from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus, DCBus


class ConverterStation(BaseComponent):
    """An AC/DC converter station attached to AC and DC buses."""

    number: PositiveInt
    ac_bus: ACBus
    dc_bus: DCBus
    neutral_bus: DCBus | None = None
    mode: str
    bridges: int
    current: Annotated[float, Unit("A")]
    commutation_reactance: Annotated[float, Unit("%")]
    secondary_voltage: Annotated[float, Unit("kV")]
    transformer_power: Annotated[float, Unit("MVA")]
    reactor_resistance: Annotated[float | None, Unit("ohm")] = None
    reactor_inductance: Annotated[float, Unit("mH")] = 0.0
    ccc_capacitance: Annotated[float, Unit("uF")] = 0.0
    frequency: Annotated[float, Unit("Hz")] = 60.0


class ConverterControl(BaseComponent):
    """Control settings associated with an LCC converter station."""

    converter: ConverterStation
    slack: str = "N"
    inverter_control_mode: str | None = None
    converter_control_type: str
    specified_value: float | None = None
    current_margin: Annotated[float, Unit("%")] = 10.0
    max_overcurrent: Annotated[float, Unit("%")] = 9999.0
    converter_angle: Annotated[float, Unit("deg")] = 0.0
    min_converter_angle: Annotated[float, Unit("deg")] = 0.0
    max_converter_angle: Annotated[float, Unit("deg")] = 0.0
    min_transformer_tap: float | None = None
    max_transformer_tap: float | None = None
    transformer_tap_steps: float | None = None
    power_control_min_dc_voltatge: Annotated[float, Unit("pu")] = 0.0
    tap_himvar_mode: str | None = None
    tap_reduced_voltage_mode: Annotated[float | None, Unit("pu")] = None
