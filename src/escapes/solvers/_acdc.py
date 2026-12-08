"""Shared models and device equations for LCC AC/DC power flow."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
from scipy.optimize import least_squares

from escapes.models.static import (
    ACBus,
    ConverterControl,
    ConverterStation,
    LTCTransformer,
    PhaseShiftingTransformer,
    SwitchedShunt,
    Transformer2W,
    TransformerControl,
    TwoTerminalLCCLine,
)
from escapes.solvers.nr import ACPFResult, PowerFlowError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from escapes.models.static import ACBus, NTWConverterTerminalData
    from escapes.system import PowerFlowCase


_RECTIFIER_K = 0.995 * 3.0 * math.sqrt(2.0) / math.pi
_COMMUTATION_FACTOR = 3.0 / math.pi


@dataclass(frozen=True)
class ConverterEnd:
    bus: ACBus
    mode: str
    control_type: str
    specified_value: float
    bridges: int
    transformer_ratio: float
    tap_pu: float
    reactance_ohm: float
    initial_angle_degrees: float
    min_angle_degrees: float
    max_angle_degrees: float
    rated_current_a: float | None


@dataclass(frozen=True)
class LCCLink:
    component: TwoTerminalLCCLine
    rectifier: ConverterEnd
    inverter: ConverterEnd
    nominal_voltage_kv: float


@dataclass(frozen=True)
class LCCPowerFlowResult:
    name: str
    circuit: str
    rectifier_bus: int
    inverter_bus: int
    current_ka: float
    rectifier_voltage_kv: float
    inverter_voltage_kv: float
    rectifier_power_mw: float
    inverter_power_mw: float
    rectifier_reactive_power_mvar: float
    inverter_reactive_power_mvar: float
    rectifier_angle_degrees: float
    inverter_angle_degrees: float
    dc_loss_mw: float
    rectifier_control: str
    inverter_control: str


@dataclass(frozen=True)
class ConverterState:
    current_ka: float
    rectifier_voltage_kv: float
    inverter_voltage_kv: float
    rectifier_angle_degrees: float
    inverter_angle_degrees: float


@dataclass
class ControlOverrides:
    transformer_taps: dict[UUID, float]
    phase_shifts: dict[UUID, float]
    switched_shunts: dict[UUID, float]


@dataclass(frozen=True)
class ShuntPowerFlowResult:
    name: str
    bus_number: int
    controlled_bus_number: int
    voltage_pu: float
    initial_reactive_injection_mvar: float
    reactive_injection_mvar: float
    control_mode: str


@dataclass(frozen=True)
class ACDCIteration:
    iteration: int
    max_voltage_change_pu: float
    max_converter_injection_change_mw: float
    controls_changed: bool


@dataclass(frozen=True)
class ACDCPowerFlowResult:
    ac_result: ACPFResult
    lcc_results: tuple[LCCPowerFlowResult, ...]
    shunts: tuple[ShuntPowerFlowResult, ...]
    iterations: tuple[ACDCIteration, ...]
    method: str

    @property
    def iteration_count(self) -> int:
        return self.iterations[-1].iteration


def build_lcc_links(system: PowerFlowCase) -> tuple[LCCLink, ...]:
    """Create normalized terminal models from PWF or NTW components."""
    links: list[LCCLink] = []
    for line in system.get_components(TwoTerminalLCCLine):
        if not line.available:
            continue
        if line.ntw_dclink is not None:
            source = line.ntw_dclink
            if source.control_type != 3:
                raise PowerFlowError(
                    f"NTW DCLINK {line.name!r} uses unsupported control type "
                    f"{source.control_type}; only type 3 is currently supported"
                )
            rectifier = _ntw_converter_end(
                source.rectifier,
                mode="R",
                control_type="P",
                specified_value=source.control_set_value,
            )
            inverter = _ntw_converter_end(
                source.inverter,
                mode="I",
                control_type="V",
                specified_value=source.voltage_setpoint_kv,
            )
            nominal_voltage = source.nominal_voltage_kv
        else:
            if (
                line.rectifier is None
                or line.inverter is None
                or line.rectifier_control is None
                or line.inverter_control is None
            ):
                raise PowerFlowError(
                    f"PWF DC line {line.name!r} is missing converter terminal "
                    "or control data"
                )
            rectifier = _pwf_converter_end(line.rectifier, line.rectifier_control)
            inverter = _pwf_converter_end(line.inverter, line.inverter_control)
            nominal_voltage = (
                line.line_data.voltage
                if line.line_data is not None and line.line_data.voltage is not None
                else 0.0
            )
        if nominal_voltage <= 0 or not math.isfinite(nominal_voltage):
            raise PowerFlowError(
                f"DC line {line.name!r} has no positive nominal voltage"
            )
        if line.resistance < 0 or not math.isfinite(line.resistance):
            raise PowerFlowError(f"DC line {line.name!r} has an invalid resistance")
        links.append(
            LCCLink(
                component=line,
                rectifier=rectifier,
                inverter=inverter,
                nominal_voltage_kv=nominal_voltage,
            )
        )
    return tuple(links)


def _pwf_converter_end(
    station: ConverterStation, control: ConverterControl
) -> ConverterEnd:
    bus_voltage = station.ac_bus.base_voltage_kv
    if (
        bus_voltage is None
        or not math.isfinite(bus_voltage)
        or bus_voltage <= 0
        or station.transformer_power <= 0
    ):
        raise PowerFlowError(
            f"PWF converter {station.number} has invalid transformer ratings"
        )
    transformer_ratio = station.secondary_voltage / bus_voltage
    tap_pu = (
        control.tap_reduced_voltage_mode
        if control.tap_reduced_voltage_mode is not None
        else 1.0
    )
    min_angle = control.min_converter_angle
    max_angle = control.max_converter_angle
    if min_angle == max_angle == control.converter_angle == 0.0:
        max_angle = 90.0
    elif min_angle == max_angle:
        max_angle = min_angle + 1e-6
    reactance_ohm = (
        station.commutation_reactance
        / 100.0
        * station.secondary_voltage**2
        / station.transformer_power
    )
    return _converter_end(
        station.ac_bus,
        mode=station.mode,
        control_type=control.converter_control_type,
        specified_value=control.specified_value,
        bridges=station.bridges,
        transformer_ratio=transformer_ratio,
        tap_pu=tap_pu,
        reactance_ohm=reactance_ohm,
        initial_angle_degrees=control.converter_angle,
        min_angle_degrees=min_angle,
        max_angle_degrees=max_angle,
        rated_current_a=station.current,
    )


def _ntw_converter_end(
    terminal: NTWConverterTerminalData,
    *,
    mode: str,
    control_type: str,
    specified_value: float,
) -> ConverterEnd:
    return _converter_end(
        terminal.ac_bus,
        mode=mode,
        control_type=control_type,
        specified_value=specified_value,
        bridges=terminal.number_of_converters,
        transformer_ratio=terminal.transformer_ratio,
        tap_pu=terminal.tap_pu,
        reactance_ohm=terminal.transformer_reactance_ohm,
        initial_angle_degrees=terminal.converter_angle_degrees,
        min_angle_degrees=terminal.min_converter_angle_degrees,
        max_angle_degrees=90.0,
        rated_current_a=None,
    )


def _converter_end(
    bus: ACBus,
    *,
    mode: str,
    control_type: str,
    specified_value: float | None,
    bridges: int,
    transformer_ratio: float,
    tap_pu: float,
    reactance_ohm: float,
    initial_angle_degrees: float,
    min_angle_degrees: float,
    max_angle_degrees: float,
    rated_current_a: float | None,
) -> ConverterEnd:
    normalized_mode = mode.strip().upper()
    normalized_control = control_type.strip().upper()
    if normalized_mode not in {"R", "I"}:
        raise PowerFlowError(
            f"converter at bus {bus.number} has unsupported terminal mode {mode!r}"
        )
    if normalized_control not in {"P", "I", "V", "F", "A"}:
        raise PowerFlowError(
            f"converter at bus {bus.number} has unsupported control "
            f"type {control_type!r}"
        )
    if normalized_control in {"P", "I", "V"} and specified_value is None:
        raise PowerFlowError(
            f"converter at bus {bus.number} is missing its control setpoint"
        )
    if (
        bridges <= 0
        or transformer_ratio <= 0
        or tap_pu <= 0
        or reactance_ohm < 0
        or max_angle_degrees <= min_angle_degrees
        or not all(
            math.isfinite(value)
            for value in (
                transformer_ratio,
                tap_pu,
                reactance_ohm,
                initial_angle_degrees,
                min_angle_degrees,
                max_angle_degrees,
            )
        )
    ):
        raise PowerFlowError(
            f"converter at bus {bus.number} has invalid electrical parameters"
        )
    return ConverterEnd(
        bus=bus,
        mode=normalized_mode,
        control_type=normalized_control,
        specified_value=float(specified_value or 0.0),
        bridges=bridges,
        transformer_ratio=transformer_ratio,
        tap_pu=tap_pu,
        reactance_ohm=reactance_ohm,
        initial_angle_degrees=initial_angle_degrees,
        min_angle_degrees=min_angle_degrees,
        max_angle_degrees=max_angle_degrees,
        rated_current_a=rated_current_a,
    )


def solve_link(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
) -> tuple[ConverterState, LCCPowerFlowResult]:
    """Solve one link's terminal controls and DC resistance equation."""
    if base_power_mva <= 0:
        raise PowerFlowError("system base power must be positive")
    rectifier_vm = voltage_by_bus.get(link.rectifier.bus.number)
    inverter_vm = voltage_by_bus.get(link.inverter.bus.number)
    if rectifier_vm is None or inverter_vm is None:
        raise PowerFlowError(
            f"DC line {link.component.name!r} references an unsolved bus"
        )
    if rectifier_vm <= 0 or inverter_vm <= 0:
        raise PowerFlowError(
            f"DC line {link.component.name!r} has a nonpositive AC terminal voltage"
        )

    controlled_ends = tuple(
        end
        for end in (link.rectifier, link.inverter)
        if end.control_type in {"P", "I", "V"}
    )
    initial_current = _initial_current(link)
    initial_values = [initial_current]
    lower_bounds = [1e-6]
    rated_currents = [
        end.rated_current_a / 1000.0
        for end in (link.rectifier, link.inverter)
        if end.rated_current_a is not None
    ]
    upper_bounds = [
        max(
            10.0,
            5.0 * max(rated_currents, default=2.0),
            5.0 * initial_current,
        )
    ]
    for end in controlled_ends:
        initial_values.append(
            min(
                max(
                    end.initial_angle_degrees,
                    end.min_angle_degrees + 1e-6,
                ),
                end.max_angle_degrees - 1e-6,
            )
        )
        lower_bounds.append(end.min_angle_degrees)
        upper_bounds.append(end.max_angle_degrees)

    def residuals(values: np.ndarray) -> np.ndarray:
        angles = {
            end.mode: float(values[index + 1])
            for index, end in enumerate(controlled_ends)
        }
        _, _, residual_values = evaluate_link_state(
            link,
            voltage_by_bus,
            base_power_mva,
            (
                float(values[0]),
                angles.get("R", link.rectifier.initial_angle_degrees),
                angles.get("I", link.inverter.initial_angle_degrees),
            ),
        )
        return np.asarray(residual_values, dtype=np.float64)

    solution = least_squares(
        residuals,
        np.asarray(initial_values, dtype=np.float64),
        bounds=(
            np.asarray(lower_bounds, dtype=np.float64),
            np.asarray(upper_bounds, dtype=np.float64),
        ),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=200,
    )
    residual = residuals(solution.x)
    if not solution.success or float(np.max(np.abs(residual))) > 1e-5:
        raise PowerFlowError(
            f"DC link {link.component.name!r} controls did not converge; "
            f"maximum normalized residual is {float(np.max(np.abs(residual))):.6g}"
        )

    angles = {
        end.mode: float(solution.x[index + 1])
        for index, end in enumerate(controlled_ends)
    }
    state, result, _ = evaluate_link_state(
        link,
        voltage_by_bus,
        base_power_mva,
        (
            float(solution.x[0]),
            angles.get("R", link.rectifier.initial_angle_degrees),
            angles.get("I", link.inverter.initial_angle_degrees),
        ),
    )
    return state, result


def initial_link_variables(link: LCCLink) -> tuple[float, float, float]:
    """Return a bounded initial current and converter-angle state."""
    angles = []
    for end in (link.rectifier, link.inverter):
        margin = min(1e-6, (end.max_angle_degrees - end.min_angle_degrees) / 4.0)
        angles.append(
            min(
                max(
                    end.initial_angle_degrees,
                    end.min_angle_degrees + margin,
                ),
                end.max_angle_degrees - margin,
            )
        )
    return _initial_current(link), angles[0], angles[1]


def evaluate_link_state(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
    variables: tuple[float, float, float],
) -> tuple[ConverterState, LCCPowerFlowResult, tuple[float, ...]]:
    """Evaluate converter powers and control equations at a joint AC/DC state."""
    current, rectifier_angle, inverter_angle = variables
    rectifier_vm = voltage_by_bus.get(link.rectifier.bus.number)
    inverter_vm = voltage_by_bus.get(link.inverter.bus.number)
    if rectifier_vm is None or inverter_vm is None:
        raise PowerFlowError(
            f"DC line {link.component.name!r} references an unsolved bus"
        )
    if rectifier_vm <= 0 or inverter_vm <= 0 or current <= 0:
        raise PowerFlowError(
            f"DC line {link.component.name!r} has a nonpositive terminal state"
        )

    rectifier_voltage = _dc_terminal_voltage(
        link.rectifier, rectifier_vm, current, rectifier_angle
    )
    inverter_voltage = _dc_terminal_voltage(
        link.inverter, inverter_vm, current, inverter_angle
    )
    residuals = [
        (
            rectifier_voltage
            - inverter_voltage
            - link.component.resistance * current
        )
        / link.nominal_voltage_kv
    ]
    for end, voltage, angle in (
        (link.rectifier, rectifier_voltage, rectifier_angle),
        (link.inverter, inverter_voltage, inverter_angle),
    ):
        if end.control_type == "P":
            residuals.append(
                (voltage * current - end.specified_value)
                / max(abs(end.specified_value), base_power_mva)
            )
        elif end.control_type == "I":
            target_current = _current_setpoint_ka(end)
            residuals.append(
                (current - target_current) / max(target_current, 0.1)
            )
        elif end.control_type == "V":
            residuals.append(
                (voltage - end.specified_value) / link.nominal_voltage_kv
            )
        else:
            residuals.append(
                (angle - end.initial_angle_degrees) / 90.0
            )

    rectifier_power = rectifier_voltage * current
    inverter_power = inverter_voltage * current
    rectifier_q = rectifier_power * math.tan(math.radians(rectifier_angle))
    inverter_q = inverter_power * math.tan(math.radians(inverter_angle))
    state = ConverterState(
        current_ka=current,
        rectifier_voltage_kv=rectifier_voltage,
        inverter_voltage_kv=inverter_voltage,
        rectifier_angle_degrees=rectifier_angle,
        inverter_angle_degrees=inverter_angle,
    )
    result = LCCPowerFlowResult(
        name=link.component.name,
        circuit=link.component.circuit,
        rectifier_bus=link.rectifier.bus.number,
        inverter_bus=link.inverter.bus.number,
        current_ka=current,
        rectifier_voltage_kv=rectifier_voltage,
        inverter_voltage_kv=inverter_voltage,
        rectifier_power_mw=rectifier_power,
        inverter_power_mw=inverter_power,
        rectifier_reactive_power_mvar=rectifier_q,
        inverter_reactive_power_mvar=inverter_q,
        rectifier_angle_degrees=rectifier_angle,
        inverter_angle_degrees=inverter_angle,
        dc_loss_mw=link.component.resistance * current**2,
        rectifier_control=link.rectifier.control_type,
        inverter_control=link.inverter.control_type,
    )
    return state, result, tuple(residuals)


def converter_injections(
    links: tuple[LCCLink, ...],
    results: tuple[LCCPowerFlowResult, ...],
) -> dict[int, tuple[float, float]]:
    """Return AC bus injections, with positive values denoting generation."""
    injections: dict[int, tuple[float, float]] = {}
    for link, result in zip(links, results, strict=True):
        for bus_number, active, reactive in (
            (
                result.rectifier_bus,
                -result.rectifier_power_mw,
                -result.rectifier_reactive_power_mvar,
            ),
            (
                result.inverter_bus,
                result.inverter_power_mw,
                -result.inverter_reactive_power_mvar,
            ),
        ):
            previous_active, previous_reactive = injections.get(bus_number, (0.0, 0.0))
            injections[bus_number] = (
                previous_active + active,
                previous_reactive + reactive,
            )
    return injections


def _dc_terminal_voltage(
    end: ConverterEnd,
    ac_voltage_pu: float,
    current_ka: float,
    angle_degrees: float,
) -> float:
    base_voltage_kv = end.bus.base_voltage_kv
    if (
        base_voltage_kv is None
        or not math.isfinite(base_voltage_kv)
        or base_voltage_kv <= 0
    ):
        raise PowerFlowError(
            f"converter at AC bus {end.bus.number} has no positive base voltage"
        )
    secondary_voltage_kv = base_voltage_kv * end.transformer_ratio
    no_load_voltage = (
        _RECTIFIER_K
        * end.bridges
        * secondary_voltage_kv
        * end.tap_pu
        * ac_voltage_pu
        * math.cos(math.radians(angle_degrees))
    )
    commutation_drop = (
        _COMMUTATION_FACTOR * end.bridges * end.reactance_ohm * current_ka
    )
    return no_load_voltage - commutation_drop


def _initial_current(link: LCCLink) -> float:
    rectifier = link.rectifier
    inverter = link.inverter
    resistance = link.component.resistance
    if rectifier.control_type == inverter.control_type == "P":
        power_difference = rectifier.specified_value - inverter.specified_value
        if power_difference > 0 and resistance > 0:
            return math.sqrt(power_difference / resistance)
    if rectifier.control_type == "P" and inverter.control_type == "V":
        if resistance > 0:
            target_voltage = inverter.specified_value
            discriminant = target_voltage**2 + (
                4.0 * resistance * rectifier.specified_value
            )
            return (math.sqrt(discriminant) - target_voltage) / (2.0 * resistance)
    rated_current = max(
        (
            end.rated_current_a / 1000.0
            for end in (rectifier, inverter)
            if end.rated_current_a is not None
        ),
        default=1.0,
    )
    return max(0.1, rated_current * 0.8)


def _current_setpoint_ka(end: ConverterEnd) -> float:
    value = end.specified_value
    if value <= 0 or not math.isfinite(value):
        raise PowerFlowError(
            f"converter at bus {end.bus.number} has an invalid current setpoint"
        )
    if end.rated_current_a is None:
        return value
    rated_ka = end.rated_current_a / 1000.0
    candidates = (value, value / 1000.0)
    viable = [current for current in candidates if 0 < current <= 5.0 * rated_ka]
    if not viable:
        raise PowerFlowError(
            f"converter at bus {end.bus.number} has a current setpoint outside "
            "its rated-current range"
        )
    return min(viable, key=lambda current: abs(current - rated_ka))


def bus_state_from_result(
    result: ACPFResult,
) -> dict[int, tuple[float, float]]:
    return {
        bus.number: (bus.voltage_magnitude_pu, bus.voltage_angle_degrees)
        for bus in result.buses
    }


def voltage_state_from_result(result: ACPFResult) -> dict[int, float]:
    return {bus.number: bus.voltage_magnitude_pu for bus in result.buses}


def build_control_overrides(system: PowerFlowCase) -> ControlOverrides:
    taps: dict[UUID, float] = {}
    phases: dict[UUID, float] = {}
    shunts: dict[UUID, float] = {}
    for transformer in system.get_components(Transformer2W):
        if not transformer.available:
            continue
        if isinstance(transformer, LTCTransformer):
            taps[transformer.uuid] = transformer.tap_pu
        if isinstance(transformer, PhaseShiftingTransformer):
            phases[transformer.uuid] = transformer.phase_shift_degrees
    for shunt in system.get_components(SwitchedShunt):
        shunts[shunt.uuid] = shunt.initial_reactive_injection
    return ControlOverrides(taps, phases, shunts)


def shunt_injections_by_bus(
    system: PowerFlowCase,
    overrides: ControlOverrides,
) -> dict[int, float]:
    injections: dict[int, float] = {}
    shunt_by_id = {shunt.uuid: shunt for shunt in system.get_components(SwitchedShunt)}
    for component_id, reactive_mvar in overrides.switched_shunts.items():
        shunt = shunt_by_id[component_id]
        if shunt.available:
            injections[shunt.from_bus.number] = (
                injections.get(shunt.from_bus.number, 0.0) + reactive_mvar
            )
    return injections


def update_control_overrides(
    system: PowerFlowCase,
    result: ACPFResult,
    overrides: ControlOverrides,
) -> bool:
    """Apply one discrete control step and a damped phase-control correction."""
    buses = result.buses_by_number
    changed = False

    for transformer in system.get_components(LTCTransformer):
        controlled_bus = transformer.controlled_bus
        if (
            not transformer.available
            or controlled_bus is None
            or transformer.min_tap_pu is None
            or transformer.max_tap_pu is None
        ):
            continue
        minimum_voltage = controlled_bus.min_voltage_pu
        maximum_voltage = controlled_bus.max_voltage_pu
        if minimum_voltage is None or maximum_voltage is None:
            raise PowerFlowError(
                f"LTC transformer {transformer.name!r} has no voltage limits "
                f"for controlled bus {controlled_bus.number}"
            )
        voltage = buses[controlled_bus.number].voltage_magnitude_pu
        if voltage < minimum_voltage:
            direction = 1.0 if controlled_bus is transformer.to_bus else -1.0
        elif voltage > maximum_voltage:
            direction = -1.0 if controlled_bus is transformer.to_bus else 1.0
        else:
            continue
        tap_range = transformer.max_tap_pu - transformer.min_tap_pu
        tap_steps = max(transformer.number_of_taps or 1, 1)
        tap_step = tap_range / tap_steps
        current_tap = overrides.transformer_taps[transformer.uuid]
        new_tap = min(
            max(
                current_tap + direction * tap_step,
                transformer.min_tap_pu,
            ),
            transformer.max_tap_pu,
        )
        if not math.isclose(new_tap, current_tap, abs_tol=1e-12):
            overrides.transformer_taps[transformer.uuid] = new_tap
            changed = True

    transformer_results = {
        (item.from_bus, item.to_bus, item.circuit, item.name): item
        for item in result.transformers
    }
    buses_by_number = result.buses_by_number
    for control in system.get_components(TransformerControl):
        transformer = control.transformer
        if (
            transformer is None
            or not transformer.available
            or control.phase_control_type.strip().upper() != "P"
            or control.specified_value is None
        ):
            continue
        flow = transformer_results.get(
            (
                transformer.from_bus.number,
                transformer.to_bus.number,
                transformer.circuit,
                transformer.name,
            )
        )
        if flow is None or abs(transformer.reactance_pu) < 1e-12:
            continue
        from_state = buses_by_number[transformer.from_bus.number]
        to_state = buses_by_number[transformer.to_bus.number]
        phase = overrides.phase_shifts.get(
            transformer.uuid,
            transformer.phase_shift_degrees
            if isinstance(transformer, PhaseShiftingTransformer)
            else 0.0,
        )
        angle_difference = math.radians(
            from_state.voltage_angle_degrees - to_state.voltage_angle_degrees - phase
        )
        derivative_mw_per_degree = (
            -from_state.voltage_magnitude_pu
            * to_state.voltage_magnitude_pu
            / transformer.reactance_pu
            * math.cos(angle_difference)
            * result.settings.base_power_mva
            * math.pi
            / 180.0
        )
        if abs(derivative_mw_per_degree) < 1e-8:
            continue
        current_power_mw = flow.active_power_from_pu * result.settings.base_power_mva
        correction = (
            control.specified_value - current_power_mw
        ) / derivative_mw_per_degree
        correction = min(max(correction, -5.0), 5.0)
        min_phase = (
            control.min_phase_shift if control.min_phase_shift is not None else -90.0
        )
        max_phase = (
            control.max_phase_shift if control.max_phase_shift is not None else 90.0
        )
        new_phase = min(max(phase + correction, min_phase), max_phase)
        if not math.isclose(new_phase, phase, abs_tol=1e-7):
            overrides.phase_shifts[transformer.uuid] = new_phase
            changed = True

    for shunt in system.get_components(SwitchedShunt):
        if not shunt.available or shunt.control_mode.strip().upper() not in {
            "D",
            "1",
        }:
            continue
        controlled_bus = shunt.controlled_bus or shunt.from_bus
        voltage = buses[controlled_bus.number].voltage_magnitude_pu
        if voltage < (shunt.min_voltage or 0.0):
            direction = 1.0
        elif voltage > (shunt.max_voltage or float("inf")):
            direction = -1.0
        else:
            continue
        active_banks = [bank for bank in shunt.banks if bank.available]
        if not active_banks:
            continue
        step = min(abs(bank.reactive_power_per_unit) for bank in active_banks)
        minimum = sum(
            min(bank.reactive_power_per_unit, 0.0) * bank.total_units
            for bank in active_banks
        )
        maximum = sum(
            max(bank.reactive_power_per_unit, 0.0) * bank.total_units
            for bank in active_banks
        )
        current_q = overrides.switched_shunts[shunt.uuid]
        new_q = min(max(current_q + direction * step, minimum), maximum)
        if not math.isclose(new_q, current_q, abs_tol=1e-9):
            overrides.switched_shunts[shunt.uuid] = new_q
            changed = True
    return changed


def shunt_results(
    system: PowerFlowCase,
    result: ACPFResult,
    overrides: ControlOverrides,
) -> tuple[ShuntPowerFlowResult, ...]:
    buses = result.buses_by_number
    return tuple(
        ShuntPowerFlowResult(
            name=shunt.name,
            bus_number=shunt.from_bus.number,
            controlled_bus_number=(shunt.controlled_bus or shunt.from_bus).number,
            voltage_pu=buses[
                (shunt.controlled_bus or shunt.from_bus).number
            ].voltage_magnitude_pu,
            initial_reactive_injection_mvar=shunt.initial_reactive_injection,
            reactive_injection_mvar=overrides.switched_shunts[shunt.uuid],
            control_mode=shunt.control_mode,
        )
        for shunt in system.get_components(SwitchedShunt)
        if shunt.available
    )
