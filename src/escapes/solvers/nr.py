"""Full AC Newton-Raphson power-flow solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from escapes.constants import (
    DEFAULT_NR_ENFORCE_Q_LIMITS,
    DEFAULT_NR_FLAT_START,
    DEFAULT_NR_MAX_ANGLE_STEP_RAD,
    DEFAULT_NR_MAX_ITERATIONS,
    DEFAULT_NR_MAX_VOLTAGE_PU,
    DEFAULT_NR_MAX_VOLTAGE_STEP_PU,
    DEFAULT_NR_MIN_VOLTAGE_PU,
    DEFAULT_NR_Q_LIMIT_TOLERANCE_MVAR,
    DEFAULT_NR_STEP_LIMITS,
    DEFAULT_NR_TOLERANCE_PU,
    DEFAULT_POWER_BASE_MVA,
)
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Generator,
    Line,
    Load,
    OptionState,
    PhaseShiftingTransformer,
    PowerFlowOption,
    ProgramConstant,
    Transformer2W,
)
from escapes.printing import (
    print_iteration_history,
    print_maximum_bus_mismatches,
)
from escapes.system import PowerFlowCase

if TYPE_CHECKING:
    from collections.abc import Mapping

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


class PowerFlowError(RuntimeError):
    """Raised when a power-flow case cannot be solved reliably."""


class PowerFlowConvergenceError(PowerFlowError):
    """Raised when Newton-Raphson fails to converge within the iteration limit."""


@dataclass(frozen=True)
class NewtonRaphsonSettings:
    """Resolved solver controls, including values read from the input system."""

    base_power_mva: float
    max_iterations: int
    active_tolerance_mw: float
    reactive_tolerance_mvar: float
    q_limit_tolerance_mvar: float
    enforce_q_limits: bool
    flat_start: bool
    step_limits: bool
    max_angle_step_rad: float
    max_voltage_step_pu: float


@dataclass(frozen=True)
class NewtonRaphsonIteration:
    """Mismatch values after evaluating one Newton-Raphson iterate."""

    iteration: int
    max_active_mismatch_pu: float
    max_reactive_mismatch_pu: float
    residual_inf_pu: float
    residual_l2_pu: float
    max_angle_step_degrees: float
    max_voltage_step_pu: float


@dataclass(frozen=True)
class ACBusPowerFlowResult:
    """Solved state and net injection for one AC bus."""

    number: int
    name: str
    bus_type: ACBusTypes
    voltage_magnitude_pu: float
    voltage_angle_degrees: float
    active_power_injection_pu: float
    reactive_power_injection_pu: float
    active_mismatch_pu: float | None
    reactive_mismatch_pu: float | None


@dataclass(frozen=True)
class ACGeneratorPowerFlowResult:
    """Solved output for a generator when its bus injection is attributable."""

    name: str
    bus_number: int
    active_power_pu: float | None
    reactive_power_pu: float | None
    output_resolved: bool


@dataclass(frozen=True)
class ACBranchPowerFlowResult:
    """Solved terminal powers for a line or transformer."""

    name: str
    circuit: str
    from_bus: int
    to_bus: int
    active_power_from_pu: float
    reactive_power_from_pu: float
    active_power_to_pu: float
    reactive_power_to_pu: float
    tap_pu: float | None
    phase_shift_degrees: float | None


@dataclass(frozen=True)
class ACPFResult:
    """Converged AC power-flow solution."""

    settings: NewtonRaphsonSettings
    buses: tuple[ACBusPowerFlowResult, ...]
    generators: tuple[ACGeneratorPowerFlowResult, ...]
    lines: tuple[ACBranchPowerFlowResult, ...]
    transformers: tuple[ACBranchPowerFlowResult, ...]
    iterations: tuple[NewtonRaphsonIteration, ...]
    q_limit_events: tuple[str, ...]

    @property
    def iteration_count(self) -> int:
        """Return the number of Newton updates used."""
        return self.iterations[-1].iteration

    @property
    def buses_by_number(self) -> Mapping[int, ACBusPowerFlowResult]:
        """Return solved bus states indexed by network bus number."""
        return {bus.number: bus for bus in self.buses}


class NewtonRaphsonACPF:
    """Solve an AC power flow with the full Newton-Raphson method.

    The case's DCTE constants and DOPC options are used when present. The
    per-unit ``tolerance`` overrides DCTE.TEPA/TEPR, while the individual
    MW/MVAr tolerance arguments take precedence over it. ``print_iterations``
    writes the active and reactive mismatch at each iterate.
    """

    def __init__(
        self,
        *,
        max_iterations: int | None = None,
        tolerance: float | None = None,
        active_tolerance_mw: float | None = None,
        reactive_tolerance_mvar: float | None = None,
        print_iterations: bool = False,
    ) -> None:
        if max_iterations is not None and (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 0
        ):
            raise ValueError("max_iterations must be a non-negative integer")
        if tolerance is not None:
            self._validate_positive_finite(tolerance, "tolerance")
        if active_tolerance_mw is not None:
            self._validate_positive_finite(active_tolerance_mw, "active_tolerance_mw")
        if reactive_tolerance_mvar is not None:
            self._validate_positive_finite(
                reactive_tolerance_mvar, "reactive_tolerance_mvar"
            )
        if not isinstance(print_iterations, bool):
            raise TypeError("print_iterations must be a bool")
        self._max_iterations = max_iterations
        self._tolerance = tolerance
        self._active_tolerance_mw = active_tolerance_mw
        self._reactive_tolerance_mvar = reactive_tolerance_mvar
        self._print_iterations = print_iterations

    def solve(self, system: PowerFlowCase) -> ACPFResult:
        """Solve ``system`` without modifying its input components."""
        buses = tuple(
            sorted(
                (bus for bus in system.get_components(ACBus) if bus.available),
                key=lambda bus: bus.number,
            )
        )
        if not buses:
            raise PowerFlowError("the system has no AC buses")
        if len({bus.number for bus in buses}) != len(buses):
            raise PowerFlowError("the system contains duplicate AC bus numbers")
        if any(bus.bus_type == ACBusTypes.ISOLATED for bus in buses):
            raise PowerFlowError("isolated buses are not supported by the AC solver")

        reference_indices = [
            index
            for index, bus in enumerate(buses)
            if bus.bus_type in (ACBusTypes.REF, ACBusTypes.SLACK)
        ]
        if len(reference_indices) != 1:
            raise PowerFlowError(
                "expected exactly one system reference bus, "
                f"found {len(reference_indices)}"
            )

        settings = self._resolve_settings(system)
        bus_index = {bus.number: index for index, bus in enumerate(buses)}
        lines = tuple(line for line in system.get_components(Line) if line.available)
        transformers = tuple(
            transformer
            for transformer in system.get_components(Transformer2W)
            if transformer.available
        )
        y_bus = self._build_y_bus(
            buses,
            lines,
            transformers,
            bus_index,
            settings.base_power_mva,
        )
        self._validate_connectivity(
            buses, lines, transformers, bus_index, reference_indices[0]
        )
        generators = tuple(
            generator
            for generator in system.get_components(Generator)
            if generator.available
        )
        loads = tuple(load for load in system.get_components(Load) if load.available)
        p_specified, q_specified, q_load, generators_by_bus = self._specified_power(
            buses,
            generators,
            loads,
            bus_index,
            settings.base_power_mva,
        )

        reference_index = reference_indices[0]
        non_reference = [
            index for index in range(len(buses)) if index != reference_index
        ]
        pv_buses = [
            index for index, bus in enumerate(buses) if bus.bus_type == ACBusTypes.PV
        ]
        pq_buses = [
            index for index, bus in enumerate(buses) if bus.bus_type == ACBusTypes.PQ
        ]
        final_bus_types = [bus.bus_type for bus in buses]

        voltage_magnitudes = np.array(
            [
                1.0
                if settings.flat_start and bus.bus_type == ACBusTypes.PQ
                else bus.voltage_pu
                for bus in buses
            ],
            dtype=np.float64,
        )
        angles = np.array(
            [
                0.0 if settings.flat_start else math.radians(bus.angle_degrees)
                for bus in buses
            ],
            dtype=np.float64,
        )
        self._validate_initial_state(buses, voltage_magnitudes, angles)

        active_tolerance_pu = settings.active_tolerance_mw / settings.base_power_mva
        reactive_tolerance_pu = (
            settings.reactive_tolerance_mvar / settings.base_power_mva
        )
        iteration_metrics: list[NewtonRaphsonIteration] = []
        q_limit_events: list[str] = []
        previous_angle_step_degrees = 0.0
        previous_voltage_step_pu = 0.0

        for iteration in range(settings.max_iterations + 1):
            calculated_p, calculated_q = self._calculate_power(
                y_bus, voltage_magnitudes, angles
            )
            if settings.enforce_q_limits:
                self._apply_q_limits(
                    buses,
                    pv_buses,
                    pq_buses,
                    generators_by_bus,
                    q_load,
                    calculated_q,
                    q_specified,
                    final_bus_types,
                    settings.base_power_mva,
                    settings.q_limit_tolerance_mvar,
                    q_limit_events,
                )

            active_mismatch = p_specified[non_reference] - calculated_p[non_reference]
            reactive_mismatch = q_specified[pq_buses] - calculated_q[pq_buses]
            residuals = np.concatenate((active_mismatch, reactive_mismatch))
            max_active_mismatch = self._max_abs(active_mismatch)
            max_reactive_mismatch = self._max_abs(reactive_mismatch)
            if not math.isfinite(max_active_mismatch) or not math.isfinite(
                max_reactive_mismatch
            ):
                raise PowerFlowError("power mismatches became non-finite")
            iteration_metrics.append(
                NewtonRaphsonIteration(
                    iteration=iteration,
                    max_active_mismatch_pu=max_active_mismatch,
                    max_reactive_mismatch_pu=max_reactive_mismatch,
                    residual_inf_pu=self._max_abs(residuals),
                    residual_l2_pu=float(np.linalg.norm(residuals)),
                    max_angle_step_degrees=previous_angle_step_degrees,
                    max_voltage_step_pu=previous_voltage_step_pu,
                )
            )

            if (
                max_active_mismatch <= active_tolerance_pu
                and max_reactive_mismatch <= reactive_tolerance_pu
            ):
                result = self._build_result(
                    buses,
                    voltage_magnitudes,
                    angles,
                    calculated_p,
                    calculated_q,
                    p_specified,
                    q_specified,
                    final_bus_types,
                    settings,
                    iteration_metrics,
                    q_limit_events,
                    generators,
                    loads,
                    lines,
                    transformers,
                )
                if self._print_iterations:
                    print_iteration_history(
                        result.iterations,
                        solver_name=type(self).__name__,
                        base_power_mva=settings.base_power_mva,
                    )
                    print_maximum_bus_mismatches(
                        result.buses,
                        base_power_mva=settings.base_power_mva,
                    )
                return result
            if iteration == settings.max_iterations:
                break

            jacobian = self._build_jacobian(
                y_bus,
                voltage_magnitudes,
                angles,
                calculated_p,
                calculated_q,
                non_reference,
                pq_buses,
            )
            mismatch = np.concatenate((active_mismatch, reactive_mismatch))
            try:
                correction = np.linalg.solve(jacobian, mismatch)
            except np.linalg.LinAlgError as exc:
                raise PowerFlowError(
                    "Newton-Raphson Jacobian is singular; check network connectivity "
                    "and bus specifications"
                ) from exc

            angle_correction = correction[: len(non_reference)]
            voltage_correction = correction[len(non_reference) :]
            if settings.step_limits:
                angle_correction = np.clip(
                    angle_correction,
                    -settings.max_angle_step_rad,
                    settings.max_angle_step_rad,
                )
                voltage_correction = np.clip(
                    voltage_correction,
                    -settings.max_voltage_step_pu,
                    settings.max_voltage_step_pu,
                )
            previous_angle_step_degrees = math.degrees(self._max_abs(angle_correction))
            previous_voltage_step_pu = self._max_abs(voltage_correction)
            angles[non_reference] += angle_correction
            voltage_magnitudes[pq_buses] += voltage_correction
            self._validate_iterate(buses, voltage_magnitudes, angles)

        if self._print_iterations:
            print_iteration_history(
                iteration_metrics,
                solver_name=type(self).__name__,
                base_power_mva=settings.base_power_mva,
            )
        final_metrics = iteration_metrics[-1]
        raise PowerFlowConvergenceError(
            f"Newton-Raphson did not converge after {settings.max_iterations} "
            f"iterations; maximum active mismatch is "
            f"{final_metrics.max_active_mismatch_pu * settings.base_power_mva:.6g} MW "
            f"and reactive mismatch is "
            f"{final_metrics.max_reactive_mismatch_pu * settings.base_power_mva:.6g} "
            "MVAr"
        )

    def _resolve_settings(self, system: PowerFlowCase) -> NewtonRaphsonSettings:
        constants = {
            constant.mnemonic.strip().upper(): constant.value
            for constant in system.get_components(ProgramConstant)
        }
        options = {
            option.option.strip().upper(): option.state == OptionState.ACTIVATED
            for option in system.get_components(PowerFlowOption)
        }

        base_power_mva = self._constant_value(constants, "BASE", DEFAULT_POWER_BASE_MVA)
        self._validate_positive_finite(base_power_mva, "DCTE.BASE")

        max_iterations = self._max_iterations
        if max_iterations is None:
            iterations_value = constants.get("ACIT", DEFAULT_NR_MAX_ITERATIONS)
            self._validate_positive_finite(iterations_value, "DCTE.ACIT")
            if not float(iterations_value).is_integer():
                raise PowerFlowError("DCTE.ACIT must be an integer")
            max_iterations = int(iterations_value)

        default_tolerance = (
            self._tolerance * base_power_mva
            if self._tolerance is not None
            else DEFAULT_NR_TOLERANCE_PU * base_power_mva
        )
        active_tolerance_mw = (
            self._active_tolerance_mw
            if self._active_tolerance_mw is not None
            else self._constant_value(constants, "TEPA", default_tolerance)
        )
        reactive_tolerance_mvar = (
            self._reactive_tolerance_mvar
            if self._reactive_tolerance_mvar is not None
            else self._constant_value(constants, "TEPR", default_tolerance)
        )
        self._validate_positive_finite(active_tolerance_mw, "active tolerance")
        self._validate_positive_finite(reactive_tolerance_mvar, "reactive tolerance")
        q_limit_tolerance_mvar = self._constant_value(
            constants, "QLST", DEFAULT_NR_Q_LIMIT_TOLERANCE_MVAR
        )
        if (
            isinstance(q_limit_tolerance_mvar, bool)
            or not math.isfinite(q_limit_tolerance_mvar)
            or q_limit_tolerance_mvar < 0
        ):
            raise PowerFlowError("DCTE.QLST must be a non-negative finite number")

        step_limits = options.get("STEP", DEFAULT_NR_STEP_LIMITS)
        max_angle_step_rad = DEFAULT_NR_MAX_ANGLE_STEP_RAD
        max_voltage_step_pu = DEFAULT_NR_MAX_VOLTAGE_STEP_PU
        if step_limits:
            max_angle_step_rad = self._constant_value(
                constants, "ASTP", max_angle_step_rad
            )
            voltage_step_percent = self._constant_value(
                constants, "VSTP", max_voltage_step_pu * 100.0
            )
            self._validate_positive_finite(max_angle_step_rad, "DCTE.ASTP")
            self._validate_positive_finite(voltage_step_percent, "DCTE.VSTP")
            max_voltage_step_pu = voltage_step_percent / 100.0

        return NewtonRaphsonSettings(
            base_power_mva=base_power_mva,
            max_iterations=max_iterations,
            active_tolerance_mw=active_tolerance_mw,
            reactive_tolerance_mvar=reactive_tolerance_mvar,
            q_limit_tolerance_mvar=q_limit_tolerance_mvar,
            enforce_q_limits=options.get("QLIM", DEFAULT_NR_ENFORCE_Q_LIMITS),
            flat_start=options.get("FLAT", DEFAULT_NR_FLAT_START),
            step_limits=step_limits,
            max_angle_step_rad=max_angle_step_rad,
            max_voltage_step_pu=max_voltage_step_pu,
        )

    @staticmethod
    def _constant_value(
        constants: dict[str, float], mnemonic: str, default: float
    ) -> float:
        return constants.get(mnemonic, default)

    @staticmethod
    def _validate_positive_finite(value: float, name: str) -> None:
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")

    @staticmethod
    def _validate_initial_state(
        buses: tuple[ACBus, ...], voltage_magnitudes: FloatArray, angles: FloatArray
    ) -> None:
        if not np.all(np.isfinite(voltage_magnitudes)) or np.any(
            voltage_magnitudes <= 0
        ):
            raise PowerFlowError("initial bus voltages must be positive and finite")
        if not np.all(np.isfinite(angles)):
            raise PowerFlowError("initial bus angles must be finite")
        for index, bus in enumerate(buses):
            if (
                bus.bus_type
                in (
                    ACBusTypes.PV,
                    ACBusTypes.REF,
                    ACBusTypes.SLACK,
                )
                and voltage_magnitudes[index] <= 0
            ):
                raise PowerFlowError(
                    f"bus {bus.number} must have a positive voltage setpoint"
                )

    @staticmethod
    def _validate_iterate(
        buses: tuple[ACBus, ...], voltage_magnitudes: FloatArray, angles: FloatArray
    ) -> None:
        if not np.all(np.isfinite(angles)):
            raise PowerFlowError("bus voltage angles became non-finite")
        for index, voltage in enumerate(voltage_magnitudes):
            if not math.isfinite(float(voltage)) or not (
                DEFAULT_NR_MIN_VOLTAGE_PU <= voltage <= DEFAULT_NR_MAX_VOLTAGE_PU
            ):
                raise PowerFlowError(
                    f"bus {buses[index].number} voltage left the "
                    f"{DEFAULT_NR_MIN_VOLTAGE_PU}-{DEFAULT_NR_MAX_VOLTAGE_PU} p.u. "
                    "range; the load flow may be diverging"
                )

    @staticmethod
    def _build_y_bus(
        buses: tuple[ACBus, ...],
        lines: tuple[Line, ...],
        transformers: tuple[Transformer2W, ...],
        bus_index: dict[int, int],
        base_power_mva: float,
    ) -> ComplexArray:
        y_bus = np.zeros((len(buses), len(buses)), dtype=np.complex128)
        branches = (*lines, *transformers)
        for branch in branches:
            from_number = branch.from_bus.number
            to_number = branch.to_bus.number
            if from_number not in bus_index or to_number not in bus_index:
                raise PowerFlowError(
                    f"branch {branch.name!r} references a bus not in the system"
                )
            resistance = branch.resistance_pu
            reactance = branch.reactance_pu
            if not math.isfinite(resistance) or not math.isfinite(reactance):
                raise PowerFlowError(f"branch {branch.name!r} has non-finite impedance")
            impedance = complex(resistance, reactance)
            if impedance == 0j:
                raise PowerFlowError(
                    f"branch {branch.name!r} has zero series impedance"
                )
            susceptance = branch.susceptance * branch.susceptance_base / base_power_mva
            if not math.isfinite(susceptance):
                raise PowerFlowError(
                    f"branch {branch.name!r} has non-finite shunt susceptance"
                )

            series_admittance = 1.0 / impedance
            charging_admittance = 0.5j * susceptance
            tap_ratio = branch.tap_pu if isinstance(branch, Transformer2W) else 1.0
            phase_shift = (
                math.radians(branch.phase_shift_degrees)
                if isinstance(branch, PhaseShiftingTransformer)
                else 0.0
            )
            if not math.isfinite(tap_ratio) or tap_ratio <= 0:
                raise PowerFlowError(
                    f"branch {branch.name!r} has an invalid transformer tap"
                )
            if not math.isfinite(phase_shift):
                raise PowerFlowError(
                    f"branch {branch.name!r} has a non-finite phase shift"
                )
            tap = tap_ratio * np.exp(1j * phase_shift)
            from_index = bus_index[from_number]
            to_index = bus_index[to_number]

            y_ff = (series_admittance + charging_admittance) / abs(tap) ** 2
            y_ft = -series_admittance / np.conjugate(tap)
            y_tf = -series_admittance / tap
            y_tt = series_admittance + charging_admittance
            y_bus[from_index, from_index] += y_ff
            y_bus[from_index, to_index] += y_ft
            y_bus[to_index, from_index] += y_tf
            y_bus[to_index, to_index] += y_tt
        return y_bus

    @staticmethod
    def _validate_connectivity(
        buses: tuple[ACBus, ...],
        lines: tuple[Line, ...],
        transformers: tuple[Transformer2W, ...],
        bus_index: dict[int, int],
        reference_index: int,
    ) -> None:
        adjacency = [set[int]() for _ in buses]
        for branch in (*lines, *transformers):
            from_index = bus_index[branch.from_bus.number]
            to_index = bus_index[branch.to_bus.number]
            adjacency[from_index].add(to_index)
            adjacency[to_index].add(from_index)

        connected = {reference_index}
        pending = [reference_index]
        while pending:
            current = pending.pop()
            for neighbor in adjacency[current] - connected:
                connected.add(neighbor)
                pending.append(neighbor)
        disconnected = [
            bus.number for index, bus in enumerate(buses) if index not in connected
        ]
        if disconnected:
            raise PowerFlowError(
                f"buses are disconnected from the reference bus: {disconnected}"
            )

    @staticmethod
    def _specified_power(
        buses: tuple[ACBus, ...],
        generators: tuple[Generator, ...],
        loads: tuple[Load, ...],
        bus_index: dict[int, int],
        base_power_mva: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray, dict[int, list[Generator]]]:
        active = np.zeros(len(buses), dtype=np.float64)
        reactive = np.zeros(len(buses), dtype=np.float64)
        reactive_load = np.zeros(len(buses), dtype=np.float64)
        generators_by_bus: dict[int, list[Generator]] = {}

        for generator in generators:
            index = bus_index.get(generator.bus.number)
            if index is None:
                raise PowerFlowError(
                    f"generator {generator.name!r} references a bus not in the system"
                )
            active[index] += (
                generator.active_power * generator.active_power_base / base_power_mva
            )
            reactive[index] += (
                generator.reactive_power
                * generator.reactive_power_base
                / base_power_mva
            )
            generators_by_bus.setdefault(index, []).append(generator)
        for load in loads:
            index = bus_index.get(load.bus.number)
            if index is None:
                raise PowerFlowError(
                    f"load {load.name!r} references a bus not in the system"
                )
            active[index] -= load.active_power * load.active_power_base / base_power_mva
            reactive_power = (
                load.reactive_power * load.reactive_power_base / base_power_mva
            )
            reactive[index] -= reactive_power
            reactive_load[index] += reactive_power
        return active, reactive, reactive_load, generators_by_bus

    @staticmethod
    def _calculate_power(
        y_bus: ComplexArray, voltage_magnitudes: FloatArray, angles: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        voltage = voltage_magnitudes * np.exp(1j * angles)
        current = y_bus @ voltage
        complex_power = voltage * np.conjugate(current)
        return complex_power.real.astype(np.float64), complex_power.imag.astype(
            np.float64
        )

    @staticmethod
    def _build_jacobian(
        y_bus: ComplexArray,
        voltage_magnitudes: FloatArray,
        angles: FloatArray,
        calculated_p: FloatArray,
        calculated_q: FloatArray,
        non_reference: list[int],
        pq_buses: list[int],
    ) -> FloatArray:
        angle_column = {
            bus_index: column for column, bus_index in enumerate(non_reference)
        }
        voltage_offset = len(non_reference)
        voltage_column = {
            bus_index: voltage_offset + column
            for column, bus_index in enumerate(pq_buses)
        }
        q_row_offset = len(non_reference)
        jacobian = np.zeros((len(non_reference) + len(pq_buses),) * 2, dtype=np.float64)

        for row, bus_index in enumerate(non_reference):
            voltage_i = voltage_magnitudes[bus_index]
            for other_index in non_reference:
                conductance = y_bus[bus_index, other_index].real
                susceptance = y_bus[bus_index, other_index].imag
                angle_difference = angles[bus_index] - angles[other_index]
                if bus_index == other_index:
                    value = -calculated_q[bus_index] - susceptance * voltage_i**2
                else:
                    value = (
                        voltage_i
                        * voltage_magnitudes[other_index]
                        * (
                            conductance * math.sin(angle_difference)
                            - susceptance * math.cos(angle_difference)
                        )
                    )
                jacobian[row, angle_column[other_index]] = value

            for other_index in pq_buses:
                conductance = y_bus[bus_index, other_index].real
                susceptance = y_bus[bus_index, other_index].imag
                angle_difference = angles[bus_index] - angles[other_index]
                if bus_index == other_index:
                    value = (
                        calculated_p[bus_index] / voltage_i + conductance * voltage_i
                    )
                else:
                    value = voltage_i * (
                        conductance * math.cos(angle_difference)
                        + susceptance * math.sin(angle_difference)
                    )
                jacobian[row, voltage_column[other_index]] = value

        for q_row, bus_index in enumerate(pq_buses):
            row = q_row_offset + q_row
            voltage_i = voltage_magnitudes[bus_index]
            for other_index in non_reference:
                conductance = y_bus[bus_index, other_index].real
                susceptance = y_bus[bus_index, other_index].imag
                angle_difference = angles[bus_index] - angles[other_index]
                if bus_index == other_index:
                    value = calculated_p[bus_index] - conductance * voltage_i**2
                else:
                    value = (
                        -voltage_i
                        * voltage_magnitudes[other_index]
                        * (
                            conductance * math.cos(angle_difference)
                            + susceptance * math.sin(angle_difference)
                        )
                    )
                jacobian[row, angle_column[other_index]] = value

            for other_index in pq_buses:
                conductance = y_bus[bus_index, other_index].real
                susceptance = y_bus[bus_index, other_index].imag
                angle_difference = angles[bus_index] - angles[other_index]
                if bus_index == other_index:
                    value = (
                        calculated_q[bus_index] / voltage_i - susceptance * voltage_i
                    )
                else:
                    value = voltage_i * (
                        conductance * math.sin(angle_difference)
                        - susceptance * math.cos(angle_difference)
                    )
                jacobian[row, voltage_column[other_index]] = value
        return jacobian

    @staticmethod
    def _apply_q_limits(
        buses: tuple[ACBus, ...],
        pv_buses: list[int],
        pq_buses: list[int],
        generators_by_bus: dict[int, list[Generator]],
        reactive_load: FloatArray,
        calculated_q: FloatArray,
        q_specified: FloatArray,
        final_bus_types: list[ACBusTypes],
        base_power_mva: float,
        q_limit_tolerance_mvar: float,
        events: list[str],
    ) -> None:
        for bus_index in tuple(pv_buses):
            bus_generators = generators_by_bus.get(bus_index, [])
            if not bus_generators:
                continue
            min_limits = tuple(
                (generator.min_reactive_power, generator.reactive_power_base)
                for generator in bus_generators
            )
            max_limits = tuple(
                (generator.max_reactive_power, generator.reactive_power_base)
                for generator in bus_generators
            )
            q_min = (
                sum(
                    power * power_base / base_power_mva
                    for power, power_base in min_limits
                    if power is not None
                )
                if all(power is not None for power, _ in min_limits)
                else -math.inf
            )
            q_max = (
                sum(
                    power * power_base / base_power_mva
                    for power, power_base in max_limits
                    if power is not None
                )
                if all(power is not None for power, _ in max_limits)
                else math.inf
            )
            if q_min > q_max:
                raise PowerFlowError(
                    f"bus {buses[bus_index].number} has inconsistent reactive limits"
                )

            required_generation = calculated_q[bus_index] + reactive_load[bus_index]
            tolerance_pu = q_limit_tolerance_mvar / base_power_mva
            if q_min - tolerance_pu <= required_generation <= q_max + tolerance_pu:
                continue
            limited_generation = min(max(required_generation, q_min), q_max)
            q_specified[bus_index] = limited_generation - reactive_load[bus_index]
            pv_buses.remove(bus_index)
            pq_buses.append(bus_index)
            pq_buses.sort()
            final_bus_types[bus_index] = ACBusTypes.PQ
            events.append(
                f"bus {buses[bus_index].number} converted to PQ at reactive "
                f"generation limit {limited_generation * base_power_mva:.6g} MVAr"
            )

    @staticmethod
    def _build_result(
        buses: tuple[ACBus, ...],
        voltage_magnitudes: FloatArray,
        angles: FloatArray,
        calculated_p: FloatArray,
        calculated_q: FloatArray,
        p_specified: FloatArray,
        q_specified: FloatArray,
        final_bus_types: list[ACBusTypes],
        settings: NewtonRaphsonSettings,
        iterations: list[NewtonRaphsonIteration],
        q_limit_events: list[str],
        generators: tuple[Generator, ...],
        loads: tuple[Load, ...],
        lines: tuple[Line, ...],
        transformers: tuple[Transformer2W, ...],
    ) -> ACPFResult:
        bus_results = tuple(
            ACBusPowerFlowResult(
                number=bus.number,
                name=bus.name,
                bus_type=final_bus_types[index],
                voltage_magnitude_pu=float(voltage_magnitudes[index]),
                voltage_angle_degrees=math.degrees(float(angles[index])),
                active_power_injection_pu=float(calculated_p[index]),
                reactive_power_injection_pu=float(calculated_q[index]),
                active_mismatch_pu=(
                    float(p_specified[index] - calculated_p[index])
                    if final_bus_types[index] not in (ACBusTypes.REF, ACBusTypes.SLACK)
                    else None
                ),
                reactive_mismatch_pu=(
                    float(q_specified[index] - calculated_q[index])
                    if final_bus_types[index] == ACBusTypes.PQ
                    else None
                ),
            )
            for index, bus in enumerate(buses)
        )
        bus_index = {bus.number: index for index, bus in enumerate(buses)}
        generators_by_bus: dict[int, list[Generator]] = {}
        for generator in generators:
            index = bus_index[generator.bus.number]
            generators_by_bus.setdefault(index, []).append(generator)

        active_load_by_bus = np.zeros(len(buses), dtype=np.float64)
        reactive_load_by_bus = np.zeros(len(buses), dtype=np.float64)
        for load in loads:
            index = bus_index[load.bus.number]
            active_load_by_bus[index] += (
                load.active_power * load.active_power_base / settings.base_power_mva
            )
            reactive_load_by_bus[index] += (
                load.reactive_power * load.reactive_power_base / settings.base_power_mva
            )

        generator_results = tuple(
            ACGeneratorPowerFlowResult(
                name=generator.name,
                bus_number=generator.bus.number,
                active_power_pu=(
                    float(calculated_p[index] + active_load_by_bus[index])
                    if len(generators_by_bus[index]) == 1
                    else None
                ),
                reactive_power_pu=(
                    float(calculated_q[index] + reactive_load_by_bus[index])
                    if len(generators_by_bus[index]) == 1
                    else None
                ),
                output_resolved=len(generators_by_bus[index]) == 1,
            )
            for generator in generators
            for index in (bus_index[generator.bus.number],)
        )
        voltage = voltage_magnitudes * np.exp(1j * angles)
        line_results = NewtonRaphsonACPF._build_branch_results(
            lines, voltage, bus_index, settings.base_power_mva
        )
        transformer_results = NewtonRaphsonACPF._build_branch_results(
            transformers, voltage, bus_index, settings.base_power_mva
        )
        return ACPFResult(
            settings=settings,
            buses=bus_results,
            generators=generator_results,
            lines=line_results,
            transformers=transformer_results,
            iterations=tuple(iterations),
            q_limit_events=tuple(q_limit_events),
        )

    @staticmethod
    def _build_branch_results(
        branches: tuple[Line | Transformer2W, ...],
        voltage: ComplexArray,
        bus_index: dict[int, int],
        base_power_mva: float,
    ) -> tuple[ACBranchPowerFlowResult, ...]:
        results = []
        for branch in branches:
            impedance = complex(branch.resistance_pu, branch.reactance_pu)
            series_admittance = 1.0 / impedance
            charging_admittance = (
                0.5j * branch.susceptance * branch.susceptance_base / base_power_mva
            )
            is_transformer = isinstance(branch, Transformer2W)
            is_phase_shifter = isinstance(branch, PhaseShiftingTransformer)
            tap_ratio = branch.tap_pu if is_transformer else 1.0
            phase_shift = (
                math.radians(branch.phase_shift_degrees) if is_phase_shifter else 0.0
            )
            tap = tap_ratio * np.exp(1j * phase_shift)
            from_index = bus_index[branch.from_bus.number]
            to_index = bus_index[branch.to_bus.number]
            voltage_from = voltage[from_index]
            voltage_to = voltage[to_index]
            y_ff = (series_admittance + charging_admittance) / abs(tap) ** 2
            y_ft = -series_admittance / np.conjugate(tap)
            y_tf = -series_admittance / tap
            y_tt = series_admittance + charging_admittance
            current_from = y_ff * voltage_from + y_ft * voltage_to
            current_to = y_tf * voltage_from + y_tt * voltage_to
            power_from = voltage_from * np.conjugate(current_from)
            power_to = voltage_to * np.conjugate(current_to)
            results.append(
                ACBranchPowerFlowResult(
                    name=branch.name,
                    circuit=branch.circuit,
                    from_bus=branch.from_bus.number,
                    to_bus=branch.to_bus.number,
                    active_power_from_pu=float(power_from.real),
                    reactive_power_from_pu=float(power_from.imag),
                    active_power_to_pu=float(power_to.real),
                    reactive_power_to_pu=float(power_to.imag),
                    tap_pu=branch.tap_pu if is_transformer else None,
                    phase_shift_degrees=(
                        branch.phase_shift_degrees if is_phase_shifter else None
                    ),
                )
            )
        return tuple(results)

    @staticmethod
    def _max_abs(values: FloatArray) -> float:
        return float(np.max(np.abs(values))) if values.size else 0.0
