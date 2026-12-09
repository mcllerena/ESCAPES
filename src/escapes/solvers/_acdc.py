"""Shared models and device equations for LCC AC/DC power flow."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
from scipy.optimize import least_squares

from escapes.models.static import (
    ACBus,
    ConverterControl,
    ConverterStation,
    Line,
    LTCTransformer,
    PhaseShiftingTransformer,
    SwitchedShunt,
    Transformer2W,
    TransformerControl,
    TwoTerminalLCCLine,
)
from escapes.printing import IterationTablePrinter, print_maximum_bus_mismatches
from escapes.solvers._shunts import switched_shunt_injections
from escapes.solvers.nr import (
    ACBranchPowerFlowResult,
    ACBusPowerFlowResult,
    ACGeneratorPowerFlowResult,
    ACPFResult,
    NewtonRaphsonSettings,
    PowerFlowError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from escapes.models.static import ACBus, NTWConverterTerminalData
    from escapes.system import PowerFlowCase


_RECTIFIER_K = 3.0 * math.sqrt(2.0) / math.pi
_COMMUTATION_FACTOR = 3.0 / math.pi
_LIMIT_SWITCHES = 4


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
    min_tap_pu: float | None = None
    max_tap_pu: float | None = None
    regulates_tap: bool = False
    voltage_terminal: str | None = None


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
    rectifier_tap_pu: float = 1.0
    inverter_tap_pu: float = 1.0
    rectifier_overlap_degrees: float = 0.0
    inverter_overlap_degrees: float = 0.0


@dataclass(frozen=True)
class ConverterState:
    current_ka: float
    rectifier_voltage_kv: float
    inverter_voltage_kv: float
    rectifier_angle_degrees: float
    inverter_angle_degrees: float
    rectifier_tap_pu: float = 1.0
    inverter_tap_pu: float = 1.0


@dataclass
class ControlOverrides:
    transformer_taps: dict[UUID, float]
    phase_shifts: dict[UUID, float]
    switched_shunts: dict[UUID, float]
    phase_history: dict[UUID, tuple[float, float]] = field(default_factory=dict)
    step_directions: dict[UUID, float] = field(default_factory=dict)
    locked_devices: set[UUID] = field(default_factory=set)
    controlled_sides: dict[UUID, float] = field(default_factory=dict)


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
    converged: bool = True
    message: str = ""
    solve_time_seconds: float = 0.0

    @property
    def iteration_count(self) -> int:
        return self.iterations[-1].iteration if self.iterations else 0

    @property
    def settings(self) -> NewtonRaphsonSettings:
        return self.ac_result.settings

    @property
    def buses(self) -> tuple[ACBusPowerFlowResult, ...]:
        return self.ac_result.buses

    @property
    def generators(self) -> tuple[ACGeneratorPowerFlowResult, ...]:
        return self.ac_result.generators

    @property
    def lines(self) -> tuple[ACBranchPowerFlowResult, ...]:
        return self.ac_result.lines

    @property
    def transformers(self) -> tuple[ACBranchPowerFlowResult, ...]:
        return self.ac_result.transformers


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
                voltage_terminal="R",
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
            himvar_mode = (
                line.line_data.himvar_mode if line.line_data is not None else "N"
            )
            controls = _pwf_pole_controls(line)
            rectifier = _pwf_converter_end(
                line.rectifier,
                line.rectifier_control,
                himvar_mode=himvar_mode,
                pole_control=controls["R"],
            )
            inverter = _pwf_converter_end(
                line.inverter,
                line.inverter_control,
                himvar_mode=himvar_mode,
                pole_control=controls["I"],
            )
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


def _pwf_pole_controls(
    line: TwoTerminalLCCLine,
) -> dict[str, tuple[str, float | None, str | None]]:
    """Return each terminal's control type, setpoint, and voltage terminal.

    ANAREDE regulates the DC voltage of the pole's type-1 DC bus with the
    slack (``F``) converter; the other converter keeps its DCCV power or
    current control. Without a slack flag, the converter on the type-1 bus
    takes the voltage control.
    """
    assert line.rectifier is not None and line.inverter is not None
    assert line.rectifier_control is not None and line.inverter_control is not None
    stations = {"R": line.rectifier, "I": line.inverter}
    converter_controls = {"R": line.rectifier_control, "I": line.inverter_control}
    references = [
        mode for mode, station in stations.items() if station.dc_bus.bus_type == 1
    ]
    for mode in references:
        if stations[mode].dc_bus.voltage is None:
            raise PowerFlowError(
                f"PWF converter {stations[mode].number} connects to a type-1 DC "
                "bus without a voltage setpoint"
            )
    slack = [
        mode
        for mode, control in converter_controls.items()
        if control.slack.strip().upper() == "F"
    ]
    voltage_mode = slack[0] if slack and references else (references or [None])[0]
    controls: dict[str, tuple[str, float | None, str | None]] = {}
    for mode, control in converter_controls.items():
        if mode == voltage_mode:
            terminal = references[0]
            controls[mode] = ("V", stations[terminal].dc_bus.voltage, terminal)
            continue
        control_type = control.converter_control_type.strip().upper()
        specified_value = control.specified_value
        if control_type == "C":
            control_type = "I"
            if specified_value is not None:
                specified_value /= 1000.0
        controls[mode] = (control_type, specified_value, None)
    return controls


def _pwf_converter_end(
    station: ConverterStation,
    control: ConverterControl,
    *,
    himvar_mode: str,
    pole_control: tuple[str, float | None, str | None],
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
    control_type, specified_value, voltage_terminal = pole_control
    transformer_ratio = station.secondary_voltage / bus_voltage
    min_tap = control.min_transformer_tap
    max_tap = control.max_transformer_tap
    regulates_tap = False
    normalized_himvar_mode = himvar_mode.strip().upper()
    if normalized_himvar_mode == "H":
        if control.tap_himvar_mode is None:
            raise PowerFlowError(
                f"PWF converter {station.number} is missing its HiMVAr-mode tap"
            )
        try:
            tap_pu = float(control.tap_himvar_mode)
        except ValueError as exc:
            raise PowerFlowError(
                f"PWF converter {station.number} has an invalid HiMVAr-mode tap"
            ) from exc
        if tap_pu >= 10.0 and control.tap_himvar_mode.strip().isdigit():
            tap_pu /= 1000.0
    elif normalized_himvar_mode == "N":
        tap_pu = 1.0
        # ANAREDE holds the converter angle at its desired value and moves
        # the on-load tap whenever a tap range is given.
        regulates_tap = (
            min_tap is not None and max_tap is not None and max_tap > min_tap
        )
        if regulates_tap:
            assert min_tap is not None and max_tap is not None
            tap_pu = min(max(tap_pu, min_tap), max_tap)
    else:
        raise PowerFlowError(f"PWF DC link has unsupported HiMVAr mode {himvar_mode!r}")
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
        control_type=control_type,
        specified_value=specified_value,
        bridges=station.bridges,
        transformer_ratio=transformer_ratio,
        tap_pu=tap_pu,
        reactance_ohm=reactance_ohm,
        initial_angle_degrees=control.converter_angle,
        min_angle_degrees=min_angle,
        max_angle_degrees=max_angle,
        rated_current_a=station.current,
        min_tap_pu=min_tap if regulates_tap else None,
        max_tap_pu=max_tap if regulates_tap else None,
        regulates_tap=regulates_tap,
        voltage_terminal=voltage_terminal,
    )


def _ntw_converter_end(
    terminal: NTWConverterTerminalData,
    *,
    mode: str,
    control_type: str,
    specified_value: float,
    voltage_terminal: str | None = None,
) -> ConverterEnd:
    regulates_tap = terminal.max_tap_pu > terminal.min_tap_pu > 0
    return _converter_end(
        terminal.ac_bus,
        mode=mode,
        control_type=control_type,
        specified_value=specified_value,
        bridges=terminal.number_of_converters,
        transformer_ratio=terminal.transformer_ratio,
        tap_pu=(
            min(max(terminal.tap_pu, terminal.min_tap_pu), terminal.max_tap_pu)
            if regulates_tap
            else terminal.tap_pu
        ),
        reactance_ohm=terminal.transformer_reactance_ohm,
        initial_angle_degrees=terminal.converter_angle_degrees,
        min_angle_degrees=terminal.min_converter_angle_degrees,
        max_angle_degrees=90.0,
        rated_current_a=None,
        min_tap_pu=terminal.min_tap_pu if regulates_tap else None,
        max_tap_pu=terminal.max_tap_pu if regulates_tap else None,
        regulates_tap=regulates_tap,
        voltage_terminal=voltage_terminal,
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
    min_tap_pu: float | None = None,
    max_tap_pu: float | None = None,
    regulates_tap: bool = False,
    voltage_terminal: str | None = None,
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
        initial_angle_degrees=min(
            max(initial_angle_degrees, min_angle_degrees), max_angle_degrees
        ),
        min_angle_degrees=min_angle_degrees,
        max_angle_degrees=max_angle_degrees,
        rated_current_a=rated_current_a,
        min_tap_pu=min_tap_pu,
        max_tap_pu=max_tap_pu,
        regulates_tap=regulates_tap,
        voltage_terminal=voltage_terminal or normalized_mode,
    )


def solve_link(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
) -> tuple[ConverterState, LCCPowerFlowResult]:
    """Solve one link's terminal controls and DC resistance equation."""
    _, state, result = solve_link_with_limits(link, voltage_by_bus, base_power_mva)
    return state, result


def solve_link_with_limits(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
) -> tuple[LCCLink, ConverterState, LCCPowerFlowResult]:
    """Solve a link, moving a saturated converter tap to angle regulation.

    Returns the link with any limit-induced regulation changes, so callers can
    keep the same operating mode in later iterations.
    """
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
    current_link = link
    for _ in range(_LIMIT_SWITCHES):
        values, residual = _solve_link_variables(
            current_link, voltage_by_bus, base_power_mva
        )
        if float(np.max(np.abs(residual))) <= 1e-5:
            state, result, _ = evaluate_link_state(
                current_link, voltage_by_bus, base_power_mva, values
            )
            return current_link, state, result
        switched = _saturate_taps(current_link, values)
        if switched is current_link:
            break
        current_link = switched
    raise PowerFlowError(
        f"DC link {link.component.name!r} controls did not converge; "
        f"maximum normalized residual is {float(np.max(np.abs(residual))):.6g}"
    )


def _solve_link_variables(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
) -> tuple[tuple[float, float, float], np.ndarray]:
    initial = initial_link_variables(link)
    ends = (link.rectifier, link.inverter)
    free = [
        index
        for index, end in enumerate(ends, start=1)
        if end.control_type in {"P", "I", "V"}
    ]
    rated_currents = [
        end.rated_current_a / 1000.0 for end in ends if end.rated_current_a is not None
    ]
    lower = [1e-6]
    upper = [max(10.0, 5.0 * max(rated_currents, default=2.0), 5.0 * initial[0])]
    for index in free:
        low, high = _regulating_bounds(ends[index - 1])
        lower.append(low)
        upper.append(high)

    def expand(values: np.ndarray) -> tuple[float, float, float]:
        full = list(initial)
        full[0] = float(values[0])
        for position, index in enumerate(free, start=1):
            full[index] = float(values[position])
        return full[0], full[1], full[2]

    def residuals(values: np.ndarray) -> np.ndarray:
        _, _, residual_values = evaluate_link_state(
            link, voltage_by_bus, base_power_mva, expand(values)
        )
        return np.asarray(residual_values, dtype=np.float64)

    start = np.asarray(
        [initial[0], *(initial[index] for index in free)], dtype=np.float64
    )
    solution = least_squares(
        residuals,
        np.clip(start, lower, upper),
        bounds=(np.asarray(lower), np.asarray(upper)),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=400,
    )
    return expand(solution.x), residuals(solution.x)


def _regulating_bounds(end: ConverterEnd) -> tuple[float, float]:
    if end.regulates_tap:
        assert end.min_tap_pu is not None and end.max_tap_pu is not None
        return end.min_tap_pu, end.max_tap_pu
    return end.min_angle_degrees, end.max_angle_degrees


def _saturate_taps(link: LCCLink, values: tuple[float, float, float]) -> LCCLink:
    """Fix taps at an active limit and free the converter angle instead."""
    ends = {}
    for name, end, value in (
        ("rectifier", link.rectifier, values[1]),
        ("inverter", link.inverter, values[2]),
    ):
        if not end.regulates_tap or end.control_type not in {"P", "I", "V"}:
            continue
        assert end.min_tap_pu is not None and end.max_tap_pu is not None
        tolerance = 1e-6 * max(1.0, end.max_tap_pu)
        if value <= end.min_tap_pu + tolerance or value >= end.max_tap_pu - tolerance:
            ends[name] = replace(
                end,
                tap_pu=min(max(value, end.min_tap_pu), end.max_tap_pu),
                regulates_tap=False,
            )
    return replace(link, **ends) if ends else link


def enforce_link_limits(
    links: tuple[LCCLink, ...],
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
) -> tuple[tuple[LCCLink, ...], bool]:
    """Return links with saturated taps moved to angle regulation."""
    updated = tuple(
        solve_link_with_limits(link, voltage_by_bus, base_power_mva)[0]
        for link in links
    )
    return updated, any(new is not old for new, old in zip(updated, links, strict=True))


def valid_link_variables(link: LCCLink, state: np.ndarray) -> bool:
    """Return whether a unified iterate has positive current and valid regulators."""
    if state.shape != (3,) or not np.all(np.isfinite(state)) or state[0] <= 0:
        return False
    for end, value in zip((link.rectifier, link.inverter), state[1:], strict=True):
        if end.regulates_tap:
            if value <= 0:
                return False
        elif not end.min_angle_degrees <= value <= end.max_angle_degrees:
            return False
    return True


def seeded_link_variables(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
) -> tuple[float, float, float]:
    """Return link variables solved at fixed AC voltages, or the defaults.

    Seeding the unified Newton system with a DC solution consistent with the
    starting AC voltages avoids starting from large converter mismatches.
    """
    try:
        values, _ = _solve_link_variables(link, voltage_by_bus, base_power_mva)
    except PowerFlowError:
        return initial_link_variables(link)
    return values


def initial_link_variables(link: LCCLink) -> tuple[float, float, float]:
    """Return a bounded initial current and regulating-variable state.

    Each converter regulates its tap when a tap range is available and its
    angle otherwise.
    """
    regulators = []
    for end in (link.rectifier, link.inverter):
        if end.regulates_tap:
            regulators.append(end.tap_pu)
            continue
        margin = min(1e-6, (end.max_angle_degrees - end.min_angle_degrees) / 4.0)
        regulators.append(
            min(
                max(end.initial_angle_degrees, end.min_angle_degrees + margin),
                end.max_angle_degrees - margin,
            )
        )
    return _initial_current(link), regulators[0], regulators[1]


def _end_operating_point(end: ConverterEnd, value: float) -> tuple[float, float]:
    """Return ``(tap, angle)`` for a converter's regulating variable."""
    if end.regulates_tap:
        return value, end.initial_angle_degrees
    return end.tap_pu, value


def evaluate_link_state(
    link: LCCLink,
    voltage_by_bus: Mapping[int, float],
    base_power_mva: float,
    variables: tuple[float, float, float],
) -> tuple[ConverterState, LCCPowerFlowResult, tuple[float, ...]]:
    """Evaluate converter powers and control equations at a joint AC/DC state.

    ``variables`` holds the DC current in kA and each converter's regulating
    variable: its tap when it regulates the tap, otherwise its firing
    (rectifier) or extinction (inverter) angle in degrees.
    """
    current, rectifier_variable, inverter_variable = variables
    rectifier_vm = voltage_by_bus.get(link.rectifier.bus.number)
    inverter_vm = voltage_by_bus.get(link.inverter.bus.number)
    if rectifier_vm is None or inverter_vm is None:
        raise PowerFlowError(
            f"DC line {link.component.name!r} references an unsolved bus"
        )
    rectifier_tap, rectifier_angle = _end_operating_point(
        link.rectifier, rectifier_variable
    )
    inverter_tap, inverter_angle = _end_operating_point(
        link.inverter, inverter_variable
    )
    if (
        rectifier_vm <= 0
        or inverter_vm <= 0
        or current <= 0
        or rectifier_tap <= 0
        or inverter_tap <= 0
    ):
        raise PowerFlowError(
            f"DC line {link.component.name!r} has a nonpositive terminal state"
        )

    rectifier_voltage = _dc_terminal_voltage(
        link.rectifier, rectifier_vm, current, rectifier_angle, rectifier_tap
    )
    inverter_voltage = _dc_terminal_voltage(
        link.inverter, inverter_vm, current, inverter_angle, inverter_tap
    )
    terminal_voltages = {"R": rectifier_voltage, "I": inverter_voltage}
    residuals = [
        (rectifier_voltage - inverter_voltage - link.component.resistance * current)
        / link.nominal_voltage_kv
    ]
    for end, voltage, angle in (
        (link.rectifier, rectifier_voltage, rectifier_angle),
        (link.inverter, inverter_voltage, inverter_angle),
    ):
        if end.control_type == "P":
            residuals.append((voltage * current - end.specified_value) / base_power_mva)
        elif end.control_type == "I":
            target_current = _current_setpoint_ka(end)
            residuals.append(
                (current - target_current) / (base_power_mva / link.nominal_voltage_kv)
            )
        elif end.control_type == "V":
            controlled_voltage = terminal_voltages[end.voltage_terminal or end.mode]
            residuals.append(
                (controlled_voltage - end.specified_value) / link.nominal_voltage_kv
            )
        else:
            residuals.append((angle - end.initial_angle_degrees) / 90.0)

    rectifier_power = rectifier_voltage * current
    inverter_power = inverter_voltage * current
    rectifier_overlap = _overlap_angle(
        link.rectifier, rectifier_vm, current, rectifier_angle, rectifier_tap
    )
    inverter_overlap = _overlap_angle(
        link.inverter, inverter_vm, current, inverter_angle, inverter_tap
    )
    rectifier_q = abs(rectifier_power) * _reactive_factor(
        rectifier_angle, rectifier_overlap
    )
    inverter_q = abs(inverter_power) * _reactive_factor(
        inverter_angle, inverter_overlap
    )
    state = ConverterState(
        current_ka=current,
        rectifier_voltage_kv=rectifier_voltage,
        inverter_voltage_kv=inverter_voltage,
        rectifier_angle_degrees=rectifier_angle,
        inverter_angle_degrees=inverter_angle,
        rectifier_tap_pu=rectifier_tap,
        inverter_tap_pu=inverter_tap,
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
        rectifier_tap_pu=rectifier_tap,
        inverter_tap_pu=inverter_tap,
        rectifier_overlap_degrees=rectifier_overlap,
        inverter_overlap_degrees=inverter_overlap,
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


def _commutation_voltage_kv(
    end: ConverterEnd, ac_voltage_pu: float, tap_pu: float
) -> float:
    """Return the line-to-line valve-side voltage of one bridge transformer.

    The converter tap is on the AC (primary) side, so the valve-side voltage
    is ``Vsecondary * V_ac / tap``.
    """
    base_voltage_kv = end.bus.base_voltage_kv
    if (
        base_voltage_kv is None
        or not math.isfinite(base_voltage_kv)
        or base_voltage_kv <= 0
    ):
        raise PowerFlowError(
            f"converter at AC bus {end.bus.number} has no positive base voltage"
        )
    return base_voltage_kv * end.transformer_ratio * ac_voltage_pu / tap_pu


def _dc_terminal_voltage(
    end: ConverterEnd,
    ac_voltage_pu: float,
    current_ka: float,
    angle_degrees: float,
    tap_pu: float | None = None,
) -> float:
    """Return the DC terminal voltage of a rectifier or inverter.

    Both terminals use ``Vd = 3*sqrt(2)/pi*B*E*cos(angle) - 3/pi*B*Xc*Id``,
    with the firing angle for a rectifier and the extinction angle for an
    inverter.
    """
    secondary_voltage_kv = _commutation_voltage_kv(
        end, ac_voltage_pu, end.tap_pu if tap_pu is None else tap_pu
    )
    no_load_voltage = (
        _RECTIFIER_K
        * end.bridges
        * secondary_voltage_kv
        * math.cos(math.radians(angle_degrees))
    )
    commutation_drop = (
        _COMMUTATION_FACTOR * end.bridges * end.reactance_ohm * current_ka
    )
    return no_load_voltage - commutation_drop


def _overlap_angle(
    end: ConverterEnd,
    ac_voltage_pu: float,
    current_ka: float,
    angle_degrees: float,
    tap_pu: float,
) -> float:
    """Return the commutation overlap angle in degrees."""
    secondary_voltage_kv = _commutation_voltage_kv(end, ac_voltage_pu, tap_pu)
    angle = math.radians(angle_degrees)
    cosine = math.cos(angle) - (
        math.sqrt(2.0) * end.reactance_ohm * current_ka / secondary_voltage_kv
    )
    return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)) - angle)


def _reactive_factor(angle_degrees: float, overlap_degrees: float) -> float:
    """Return ``tan(phi)`` of an LCC including commutation overlap."""
    angle = math.radians(angle_degrees)
    overlap = math.radians(overlap_degrees)
    denominator = math.cos(2.0 * angle) - math.cos(2.0 * (angle + overlap))
    if abs(denominator) < 1e-12:
        return abs(math.tan(angle))
    numerator = (
        2.0 * overlap + math.sin(2.0 * angle) - math.sin(2.0 * (angle + overlap))
    )
    return abs(numerator / denominator)


def _initial_current(link: LCCLink) -> float:
    ends = (link.rectifier, link.inverter)
    for end in ends:
        if end.control_type == "I":
            return _current_setpoint_ka(end)
    rectifier = link.rectifier
    inverter = link.inverter
    resistance = link.component.resistance
    if rectifier.control_type == inverter.control_type == "P":
        power_difference = rectifier.specified_value - inverter.specified_value
        if power_difference > 0 and resistance > 0:
            return math.sqrt(power_difference / resistance)
    for end in ends:
        if end.control_type == "P" and end.specified_value > 0:
            return end.specified_value / link.nominal_voltage_kv
    rated_current = max(
        (
            end.rated_current_a / 1000.0
            for end in ends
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


class OuterIterationPrinter:
    """Print one AC/DC outer-iteration row as soon as its AC solve returns.

    Each row reports the mismatches at the end of that outer iteration's AC
    solve and the largest bus angle and voltage changes from the previous one.
    """

    def __init__(self, *, enabled: bool, first_iteration: int) -> None:
        self._enabled = enabled
        self._next_iteration = first_iteration
        self._previous: ACPFResult | None = None
        self._printer: IterationTablePrinter | None = None

    def add(self, result: ACPFResult) -> None:
        if not self._enabled:
            return
        if self._printer is None:
            self._printer = IterationTablePrinter(
                solver_name="NewtonRaphsonACPF",
                base_power_mva=result.settings.base_power_mva,
            )
            self._printer.start()
        angle_step = voltage_step = 0.0
        if self._previous is not None:
            previous = self._previous.buses_by_number
            for bus in result.buses:
                before = previous.get(bus.number)
                if before is None:
                    continue
                angle_step = max(
                    angle_step,
                    abs(bus.voltage_angle_degrees - before.voltage_angle_degrees),
                )
                voltage_step = max(
                    voltage_step,
                    abs(bus.voltage_magnitude_pu - before.voltage_magnitude_pu),
                )
        self._printer.row(
            replace(
                result.iterations[-1],
                iteration=self._next_iteration,
                max_angle_step_degrees=angle_step,
                max_voltage_step_pu=voltage_step,
            )
        )
        self._next_iteration += 1
        self._previous = result

    def finish(self, result: ACPFResult) -> None:
        """Print the bus mismatch summary of the final AC state."""
        if self._enabled:
            print_maximum_bus_mismatches(
                result.buses, base_power_mva=result.settings.base_power_mva
            )


class ACSolveFailedError(Exception):
    """Internal signal that an AC subproblem returned without converging."""

    def __init__(self, result: ACPFResult) -> None:
        super().__init__(result.message)
        self.result = result


def nonconverged_acdc_result(
    system: PowerFlowCase,
    *,
    ac_results: Sequence[ACPFResult],
    history: Sequence[ACDCIteration],
    overrides: ControlOverrides,
    method: str,
    message: str,
    printer: OuterIterationPrinter,
) -> ACDCPowerFlowResult:
    """Return the last AC/DC state of a run that did not converge."""
    ac_result = ac_results[-1]
    printer.finish(ac_result)
    return ACDCPowerFlowResult(
        ac_result=ac_result,
        lcc_results=(),
        shunts=shunt_results(system, ac_result, overrides),
        iterations=tuple(history),
        method=method,
        converged=False,
        message=message,
    )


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
    return switched_shunt_injections(system, overrides.switched_shunts)


def update_control_overrides(
    system: PowerFlowCase,
    result: ACPFResult,
    overrides: ControlOverrides,
) -> bool:
    """Apply one outer-loop step of LTC, phase-shifter, and switched-shunt control.

    LTCs and switched shunts move one discrete step and are locked once they
    reverse direction, which stops hunting across a band narrower than a step.
    Phase shifters use a secant estimate of their MW-per-degree sensitivity and
    stop inside the active-power tolerance.
    """
    buses = result.buses_by_number
    changed = False
    adjacency: dict[int, list[tuple[int, UUID]]] | None = None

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
        if minimum_voltage <= voltage <= maximum_voltage:
            continue
        # The tap is on the from side (V_from = tap * V_to): raising it lifts
        # from-side voltages and lowers to-side voltages.
        side = overrides.controlled_sides.get(transformer.uuid)
        if side is None:
            if adjacency is None:
                adjacency = _network_adjacency(system)
            side = _controlled_side(adjacency, transformer, controlled_bus)
            overrides.controlled_sides[transformer.uuid] = side
        direction = side if voltage < minimum_voltage else -side
        if not _step_allowed(overrides, transformer.uuid, direction):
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
        measured_at_to = (
            control.measurement_bus is not None
            and control.measurement_bus.number == transformer.to_bus.number
            and transformer.to_bus.number != transformer.from_bus.number
        )
        measured_flow_pu = (
            flow.active_power_to_pu if measured_at_to else flow.active_power_from_pu
        )
        current_power_mw = measured_flow_pu * result.settings.base_power_mva
        error_mw = control.specified_value - current_power_mw
        if abs(error_mw) <= result.settings.active_tolerance_mw:
            continue
        angle_difference = math.radians(
            from_state.voltage_angle_degrees - to_state.voltage_angle_degrees - phase
        )
        derivative_mw_per_degree = (
            (1.0 if measured_at_to else -1.0)
            * from_state.voltage_magnitude_pu
            * to_state.voltage_magnitude_pu
            / transformer.reactance_pu
            * math.cos(angle_difference)
            * result.settings.base_power_mva
            * math.pi
            / 180.0
        )
        if abs(derivative_mw_per_degree) < 1e-8:
            continue
        # The local derivative ignores the rest of the network's series
        # impedance; the secant from the previous move measures it.
        previous = overrides.phase_history.get(transformer.uuid)
        if previous is not None and abs(phase - previous[0]) > 1e-6:
            secant = (current_power_mw - previous[1]) / (phase - previous[0])
            if secant * derivative_mw_per_degree > 0 and abs(secant) > 1e-3:
                derivative_mw_per_degree = secant
        overrides.phase_history[transformer.uuid] = (phase, current_power_mw)
        correction = error_mw / derivative_mw_per_degree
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
        if not active_banks or not _step_allowed(overrides, shunt.uuid, direction):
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


def _network_adjacency(system: PowerFlowCase) -> dict[int, list[tuple[int, UUID]]]:
    adjacency: dict[int, list[tuple[int, UUID]]] = {}
    for component_type in (Line, Transformer2W):
        for branch in system.get_components(component_type):
            if not branch.available:
                continue
            first, second = branch.from_bus.number, branch.to_bus.number
            adjacency.setdefault(first, []).append((second, branch.uuid))
            adjacency.setdefault(second, []).append((first, branch.uuid))
    return adjacency


def _controlled_side(
    adjacency: dict[int, list[tuple[int, UUID]]],
    transformer: Transformer2W,
    controlled_bus: ACBus,
    max_depth: int = 8,
) -> float:
    """Return +1 when the controlled bus lies on the tap (from) side, else -1.

    Remote buses are assigned to the terminal they reach in fewer branches
    without passing through the transformer itself.
    """
    if controlled_bus.number == transformer.from_bus.number:
        return 1.0
    if controlled_bus.number == transformer.to_bus.number:
        return -1.0
    targets = {transformer.from_bus.number: 1.0, transformer.to_bus.number: -1.0}
    frontier = [controlled_bus.number]
    visited = {controlled_bus.number}
    for _ in range(max_depth):
        reached = [targets[number] for number in frontier if number in targets]
        if reached:
            return reached[0]
        next_frontier = []
        for number in frontier:
            for neighbour, branch_id in adjacency.get(number, ()):
                if branch_id != transformer.uuid and neighbour not in visited:
                    visited.add(neighbour)
                    next_frontier.append(neighbour)
        frontier = next_frontier
    return -1.0


def _step_allowed(overrides: ControlOverrides, device: UUID, direction: float) -> bool:
    """Record a discrete step direction and lock a device that reverses."""
    if device in overrides.locked_devices:
        return False
    previous = overrides.step_directions.get(device)
    if previous is not None and previous != direction:
        overrides.locked_devices.add(device)
        return False
    overrides.step_directions[device] = direction
    return True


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
