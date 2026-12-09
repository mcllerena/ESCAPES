"""Full AC Newton-Raphson power-flow solver."""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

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
from escapes.models.network_reduction import (
    ZERO_IMPEDANCE_THRESHOLD_PU,
    assign_island_reference_buses,
    reduce_low_impedance_branches,
)
from escapes.models.static import (
    ACBranch,
    ACBus,
    ACBusTypes,
    ControllableSeriesCompensator,
    Generator,
    Line,
    Load,
    OptionState,
    PhaseShiftingTransformer,
    PowerFlowOption,
    ProgramConstant,
    SeriesCapacitor,
    StaticVARCompensator,
    Transformer2W,
    TransformerControl,
)
from escapes.printing import (
    IterationTablePrinter,
    print_maximum_bus_mismatches,
)
from escapes.solvers._shunts import switched_shunt_injections
from escapes.system import PowerFlowCase

if TYPE_CHECKING:
    from collections.abc import Mapping

    from escapes.solvers._acdc import ACDCPowerFlowResult, LCCLink

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


class PowerFlowError(RuntimeError):
    """Raised when a power-flow case cannot be solved reliably."""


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
    low_impedance_threshold_pu: float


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
    representative_bus: int | None = None
    collapsed: bool = False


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
class _SVCControl:
    bus_index: int
    controlled_bus_index: int
    mode: str
    slope: float
    reference_voltage_pu: float
    minimum_reactive_pu: float
    maximum_reactive_pu: float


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
    converged: bool = field(default=True, kw_only=True)
    message: str = field(default="", kw_only=True)
    solve_time_seconds: float = field(default=0.0, kw_only=True)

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
        warm_start: bool = True,
        approach: Literal["ac", "sequential", "unified"] = "ac",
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
        if not isinstance(warm_start, bool):
            raise TypeError("warm_start must be a bool")
        if approach not in {"ac", "sequential", "unified"}:
            raise ValueError("approach must be 'ac', 'sequential', or 'unified'")
        self._max_iterations = max_iterations
        self._tolerance = tolerance
        self._active_tolerance_mw = active_tolerance_mw
        self._reactive_tolerance_mvar = reactive_tolerance_mvar
        self._print_iterations = print_iterations
        self._warm_start = warm_start
        self._approach = approach

    def solve(
        self,
        system: PowerFlowCase,
        *,
        additional_power_injections: Mapping[int, tuple[float, float]] | None = None,
        initial_bus_state: Mapping[int, tuple[float, float]] | None = None,
        transformer_tap_overrides: Mapping[UUID, float] | None = None,
        phase_shift_overrides: Mapping[UUID, float] | None = None,
        shunt_power_injections: Mapping[int, float] | None = None,
        _unified_links: tuple[LCCLink, ...] | None = None,
    ) -> ACPFResult | ACDCPowerFlowResult:
        """Solve ``system`` without modifying its input components.

        A run that does not converge is not an exception: the last iterate is
        returned with ``result.converged`` set to ``False`` and the reason in
        ``result.message``. The wall-clock solve time is stored in
        ``result.solve_time_seconds``.
        """
        start_time = time.perf_counter()
        result = self._solve(
            system,
            additional_power_injections=additional_power_injections,
            initial_bus_state=initial_bus_state,
            transformer_tap_overrides=transformer_tap_overrides,
            phase_shift_overrides=phase_shift_overrides,
            shunt_power_injections=shunt_power_injections,
            _unified_links=_unified_links,
        )
        elapsed_seconds = time.perf_counter() - start_time
        if self._print_iterations and not result.converged:
            print(f"\nDid not converge after {elapsed_seconds:.2f} s: {result.message}")
        return replace(result, solve_time_seconds=elapsed_seconds)

    def _solve(
        self,
        system: PowerFlowCase,
        *,
        additional_power_injections: Mapping[int, tuple[float, float]] | None = None,
        initial_bus_state: Mapping[int, tuple[float, float]] | None = None,
        transformer_tap_overrides: Mapping[UUID, float] | None = None,
        phase_shift_overrides: Mapping[UUID, float] | None = None,
        shunt_power_injections: Mapping[int, float] | None = None,
        _unified_links: tuple[LCCLink, ...] | None = None,
    ) -> ACPFResult | ACDCPowerFlowResult:
        """Solve ``system`` without modifying its input components."""
        if self._approach == "sequential":
            from escapes.solvers.sequential_acdc_nr import (
                SequentialACDCNewtonRaphson,
            )

            return SequentialACDCNewtonRaphson(
                max_iterations=self._max_iterations or 30,
                tolerance=self._tolerance or DEFAULT_NR_TOLERANCE_PU,
                ac_max_iterations=self._max_iterations,
                active_tolerance_mw=self._active_tolerance_mw,
                reactive_tolerance_mvar=self._reactive_tolerance_mvar,
                print_iterations=self._print_iterations,
                warm_start=self._warm_start,
            ).solve(system)
        if self._approach == "unified":
            from escapes.solvers.unified_acdc_nr import UnifiedACDCNewtonRaphson

            return UnifiedACDCNewtonRaphson(
                max_iterations=self._max_iterations or 30,
                tolerance=self._tolerance or DEFAULT_NR_TOLERANCE_PU,
                active_tolerance_mw=self._active_tolerance_mw,
                reactive_tolerance_mvar=self._reactive_tolerance_mvar,
                print_iterations=self._print_iterations,
                warm_start=self._warm_start,
            ).solve(system)
        reported_buses = tuple(
            sorted(
                (bus for bus in system.get_components(ACBus) if bus.available),
                key=lambda bus: bus.number,
            )
        )
        if not reported_buses:
            raise PowerFlowError("the system has no AC buses")
        if len({bus.number for bus in reported_buses}) != len(reported_buses):
            raise PowerFlowError("the system contains duplicate AC bus numbers")
        isolated_numbers = {
            bus.number for bus in reported_buses if bus.bus_type == ACBusTypes.ISOLATED
        }
        lines: tuple[ACBranch, ...] = tuple(
            branch
            for component_type in (Line, SeriesCapacitor)
            for branch in system.get_components(component_type)
            if branch.available
            and (
                not isinstance(branch, SeriesCapacitor)
                or branch.from_breaker_status
                and branch.to_breaker_status
            )
        )
        transformers = tuple(
            transformer
            for transformer in system.get_components(Transformer2W)
            if transformer.available
        )
        lines, transformers = self._apply_series_compensators(
            lines,
            transformers,
            tuple(
                component
                for component in system.get_components(ControllableSeriesCompensator)
                if component.available
            ),
        )
        generators = tuple(
            generator
            for generator in system.get_components(Generator)
            if generator.available
        )
        loads = tuple(load for load in system.get_components(Load) if load.available)
        controlled_branch_ids = frozenset(
            control.transformer.uuid
            for control in system.get_components(TransformerControl)
            if control.available and control.transformer is not None
        )
        attached_isolated_buses = {
            bus_number
            for branch in (*lines, *transformers)
            for bus_number in (branch.from_bus.number, branch.to_bus.number)
            if bus_number in isolated_numbers
        }
        attached_isolated_buses.update(
            component.bus.number
            for component in (*generators, *loads)
            if component.bus.number in isolated_numbers
        )
        if attached_isolated_buses:
            raise PowerFlowError(
                "isolated buses are not supported by the AC solver when connected "
                f"to active components: {sorted(attached_isolated_buses)}"
            )
        original_buses = tuple(
            bus for bus in reported_buses if bus.number not in isolated_numbers
        )
        if not original_buses:
            raise PowerFlowError("the system has no active AC buses")

        settings = self._resolve_settings(system)
        reduction = reduce_low_impedance_branches(
            original_buses,
            (*lines, *transformers),
            threshold_pu=settings.low_impedance_threshold_pu,
            controlled_branch_ids=controlled_branch_ids,
        )
        buses = reduction.buses
        bus_index = reduction.bus_number_to_reduced_index
        branch_ids = {branch.uuid for branch in (*lines, *transformers)}
        unknown_override_ids = (
            set(transformer_tap_overrides or {}) | set(phase_shift_overrides or {})
        ).difference(branch_ids)
        if unknown_override_ids:
            raise PowerFlowError(
                "transformer overrides reference unknown branches: "
                f"{sorted(str(identifier) for identifier in unknown_override_ids)}"
            )
        if shunt_power_injections is None:
            shunt_power_injections = switched_shunt_injections(system)
        y_bus = self._build_sparse_y_bus(
            buses,
            lines,
            transformers,
            bus_index,
            settings.base_power_mva,
            transformer_tap_overrides=transformer_tap_overrides,
            phase_shift_overrides=phase_shift_overrides,
            shunt_power_injections=shunt_power_injections,
            fixed_bus_shunts={
                bus.number: (bus.shunt_conductance, bus.shunt_susceptance)
                for bus in original_buses
                if bus.shunt_status
            },
        )
        active_generation = np.zeros(len(buses), dtype=np.float64)
        for generator in generators:
            index = bus_index.get(generator.bus.number)
            if index is None:
                raise PowerFlowError(
                    f"generator {generator.name!r} references a bus not in the system"
                )
            active_generation[index] += (
                generator.active_power
                * generator.active_power_base
                / settings.base_power_mva
            )
        final_bus_types = list(
            assign_island_reference_buses(buses, y_bus, active_generation)
        )
        reference_indices = [
            index
            for index, bus_type in enumerate(final_bus_types)
            if bus_type in (ACBusTypes.REF, ACBusTypes.SLACK)
        ]
        p_specified, q_specified, q_load, generators_by_bus = self._specified_power(
            buses,
            generators,
            loads,
            bus_index,
            settings.base_power_mva,
        )
        svc_controls: list[_SVCControl] = []
        for svc in system.get_components(StaticVARCompensator):
            if not svc.available or svc.state.strip().upper() == "D":
                continue
            index = bus_index.get(svc.bus.number)
            if index is None:
                raise PowerFlowError(
                    f"static VAR compensator {svc.name!r} references a missing bus"
                )
            controlled_bus = svc.controlled_bus or svc.bus
            controlled_index = bus_index.get(controlled_bus.number)
            if controlled_index is None:
                raise PowerFlowError(
                    f"static VAR compensator {svc.name!r} controls a missing bus"
                )
            slope = (svc.slope or 0.0) * 0.01
            if final_bus_types[index] == ACBusTypes.PQ and abs(slope) > 1e-12:
                svc_controls.append(
                    _SVCControl(
                        bus_index=index,
                        controlled_bus_index=controlled_index,
                        mode=svc.control_mode.strip().upper(),
                        slope=slope,
                        reference_voltage_pu=controlled_bus.voltage_pu,
                        minimum_reactive_pu=(
                            svc.min_reactive_generation / settings.base_power_mva
                            if svc.min_reactive_generation is not None
                            else -math.inf
                        ),
                        maximum_reactive_pu=(
                            svc.max_reactive_generation / settings.base_power_mva
                            if svc.max_reactive_generation is not None
                            else math.inf
                        ),
                    )
                )
            elif svc.reactive_generation is not None:
                q_specified[index] += svc.reactive_generation / settings.base_power_mva
        for number, (active_mw, reactive_mvar) in (
            additional_power_injections or {}
        ).items():
            index = bus_index.get(number)
            if index is None:
                raise PowerFlowError(
                    f"additional power injection references missing bus {number}"
                )
            if not math.isfinite(active_mw) or not math.isfinite(reactive_mvar):
                raise PowerFlowError(
                    f"additional power injection at bus {number} is non-finite"
                )
            p_specified[index] += active_mw / settings.base_power_mva
            q_specified[index] += reactive_mvar / settings.base_power_mva

        reference_set = set(reference_indices)
        non_reference = [
            index for index in range(len(buses)) if index not in reference_set
        ]
        pv_buses = [
            index
            for index, bus_type in enumerate(final_bus_types)
            if bus_type == ACBusTypes.PV
        ]
        pq_buses = [
            index
            for index, bus_type in enumerate(final_bus_types)
            if bus_type == ACBusTypes.PQ
        ]

        if initial_bus_state is not None:
            unknown_buses = set(initial_bus_state).difference(bus_index)
            if unknown_buses:
                raise PowerFlowError(
                    f"initial bus state references missing buses: "
                    f"{sorted(unknown_buses)}"
                )
            initial_states = [
                self._initial_state_for_reduced_bus(
                    original_buses,
                    reduction.members[index],
                    reduction.representative_indices[index],
                    initial_bus_state,
                )
                for index in range(len(buses))
            ]
            voltage_magnitudes = np.array(
                [state[0] for state in initial_states], dtype=np.float64
            )
            angles = np.radians(
                np.array([state[1] for state in initial_states], dtype=np.float64)
            )
        else:
            parsed_voltage = np.array(
                [bus.voltage_pu for bus in buses], dtype=np.float64
            )
            parsed_angles = np.radians(
                np.array([bus.angle_degrees for bus in buses], dtype=np.float64)
            )
            flat_voltage = np.array(
                [
                    bus.voltage_pu
                    if final_bus_types[index]
                    in (ACBusTypes.PV, ACBusTypes.REF, ACBusTypes.SLACK)
                    else 1.0
                    for index, bus in enumerate(buses)
                ],
                dtype=np.float64,
            )
            flat_angles = np.zeros(len(buses), dtype=np.float64)
            if self._warm_start and not settings.flat_start:
                voltage_magnitudes, angles = parsed_voltage, parsed_angles
            else:
                voltage_magnitudes, angles = flat_voltage, flat_angles
        warm_start_p = p_specified
        if _unified_links:
            from escapes.solvers._acdc import (
                converter_injections,
                evaluate_link_state,
                seeded_link_variables,
            )

            initial_voltage_by_bus = {
                number: float(voltage_magnitudes[index])
                for number, index in bus_index.items()
            }
            link_variables = np.asarray(
                [
                    seeded_link_variables(
                        link, initial_voltage_by_bus, settings.base_power_mva
                    )
                    for link in _unified_links
                ],
                dtype=np.float64,
            )
            # Include the seeded converter power so warm-start angles reflect
            # the HVDC transfers instead of an AC-only operating point.
            seeded_results = tuple(
                evaluate_link_state(
                    link,
                    initial_voltage_by_bus,
                    settings.base_power_mva,
                    (
                        float(link_variables[index, 0]),
                        float(link_variables[index, 1]),
                        float(link_variables[index, 2]),
                    ),
                )[1]
                for index, link in enumerate(_unified_links)
            )
            warm_start_p = p_specified.copy()
            for number, (active_mw, _) in converter_injections(
                _unified_links, seeded_results
            ).items():
                if number in bus_index:
                    warm_start_p[bus_index[number]] += (
                        active_mw / settings.base_power_mva
                    )
        else:
            link_variables = np.empty((0, 3), dtype=np.float64)
        if (
            initial_bus_state is None
            and self._warm_start
            and not settings.flat_start
            and non_reference
        ):
            angles = self._warm_start_angles(
                y_bus,
                voltage_magnitudes,
                angles,
                warm_start_p,
                non_reference,
                pq_buses,
            )
        self._validate_initial_state(buses, voltage_magnitudes, angles)

        active_tolerance_pu = settings.active_tolerance_mw / settings.base_power_mva
        reactive_tolerance_pu = (
            settings.reactive_tolerance_mvar / settings.base_power_mva
        )
        unified_tolerance_pu = max(1e-5, active_tolerance_pu, reactive_tolerance_pu)
        iteration_metrics: list[NewtonRaphsonIteration] = []
        q_limit_events: list[str] = []
        previous_angle_step_degrees = 0.0
        previous_voltage_step_pu = 0.0
        printer = (
            IterationTablePrinter(
                solver_name=type(self).__name__,
                base_power_mva=settings.base_power_mva,
            )
            if self._print_iterations
            else None
        )
        if printer is not None:
            printer.start()

        def finish(*, converged: bool, message: str) -> ACPFResult:
            """Build the result at the current iterate and print its mismatches."""

            result = self._build_result(
                buses,
                voltage_magnitudes,
                angles,
                calculated_p,
                calculated_q,
                p_specified_iteration,
                q_specified_iteration + svc_q_by_bus,
                final_bus_types,
                settings,
                iteration_metrics,
                q_limit_events,
                generators,
                loads,
                lines,
                transformers,
                transformer_tap_overrides or {},
                phase_shift_overrides or {},
                original_buses=original_buses,
                reported_buses=reported_buses,
                bus_index=bus_index,
            )
            if self._print_iterations:
                print_maximum_bus_mismatches(
                    result.buses,
                    base_power_mva=settings.base_power_mva,
                )
            return replace(result, converged=converged, message=message)

        for iteration in range(settings.max_iterations + 1):
            calculated_p, calculated_q = self._calculate_power(
                y_bus, voltage_magnitudes, angles
            )
            svc_q_by_bus, svc_derivatives = self._svc_injections(
                svc_controls, voltage_magnitudes, len(buses)
            )
            if settings.enforce_q_limits:
                # Limits are written to the base specification so they persist
                # when unified converter injections are added below.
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
            p_specified_iteration = p_specified
            q_specified_iteration = q_specified
            link_results = ()
            dc_residuals = np.empty(0, dtype=np.float64)
            if _unified_links:
                from escapes.solvers._acdc import (
                    converter_injections,
                    evaluate_link_state,
                )

                voltage_by_bus = {
                    number: float(voltage_magnitudes[index])
                    for number, index in bus_index.items()
                }
                link_evaluations = tuple(
                    evaluate_link_state(
                        link,
                        voltage_by_bus,
                        settings.base_power_mva,
                        (
                            float(link_variables[index, 0]),
                            float(link_variables[index, 1]),
                            float(link_variables[index, 2]),
                        ),
                    )
                    for index, link in enumerate(_unified_links)
                )
                link_results = tuple(item[1] for item in link_evaluations)
                link_residual_values = tuple(
                    residual for item in link_evaluations for residual in item[2]
                )
                if any(len(item[2]) != 3 for item in link_evaluations):
                    raise PowerFlowError(
                        "unified DC links must each provide three control equations"
                    )
                dc_residuals = np.asarray(link_residual_values, dtype=np.float64)
                p_specified_iteration = p_specified.copy()
                q_specified_iteration = q_specified.copy()
                for number, (active_mw, reactive_mvar) in converter_injections(
                    _unified_links, link_results
                ).items():
                    index = bus_index.get(number)
                    if index is None:
                        raise PowerFlowError(
                            f"DC converter references missing AC bus {number}"
                        )
                    p_specified_iteration[index] += active_mw / settings.base_power_mva
                    q_specified_iteration[index] += (
                        reactive_mvar / settings.base_power_mva
                    )

            active_mismatch = (
                p_specified_iteration[non_reference] - calculated_p[non_reference]
            )
            reactive_mismatch = (
                q_specified_iteration[pq_buses]
                + svc_q_by_bus[pq_buses]
                - calculated_q[pq_buses]
            )
            ac_residuals = np.concatenate((active_mismatch, reactive_mismatch))
            residuals = np.concatenate((ac_residuals, dc_residuals))
            max_active_mismatch = self._max_abs(active_mismatch)
            max_reactive_mismatch = self._max_abs(reactive_mismatch)
            max_dc_mismatch = self._max_abs(dc_residuals)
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
            if printer is not None:
                printer.row(iteration_metrics[-1])

            if (
                max_active_mismatch <= active_tolerance_pu
                and max_reactive_mismatch <= reactive_tolerance_pu
                and max_dc_mismatch <= unified_tolerance_pu
            ):
                return finish(converged=True, message="")
            if iteration == settings.max_iterations:
                break

            jacobian = self._build_sparse_jacobian(
                y_bus,
                voltage_magnitudes,
                angles,
                calculated_p,
                calculated_q,
                non_reference,
                pq_buses,
            )
            if svc_controls:
                jacobian = jacobian + self._svc_jacobian(
                    svc_derivatives,
                    non_reference,
                    pq_buses,
                    jacobian.shape,
                )
            if _unified_links:
                jacobian = self._augment_unified_jacobian(
                    jacobian,
                    _unified_links,
                    link_variables,
                    voltage_magnitudes,
                    buses,
                    bus_index,
                    non_reference,
                    pq_buses,
                    settings.base_power_mva,
                )
            mismatch = np.concatenate((ac_residuals, -dc_residuals))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    correction = spsolve(jacobian, mismatch)
            except (MatrixRankWarning, RuntimeError, ValueError) as exc:
                raise PowerFlowError(
                    "Newton-Raphson Jacobian is singular; check network connectivity "
                    "and bus specifications"
                ) from exc
            if not np.all(np.isfinite(correction)):
                raise PowerFlowError(
                    "Newton-Raphson Jacobian solve produced a non-finite correction"
                )

            angle_correction = correction[: len(non_reference)]
            ac_state_size = len(non_reference) + len(pq_buses)
            voltage_correction = correction[len(non_reference) : ac_state_size]
            link_correction = correction[ac_state_size:].reshape((-1, 3))
            if settings.step_limits:
                # Scale the whole correction so the largest component meets its
                # limit; clipping components independently would rotate the
                # Newton direction and can destroy its descent property.
                largest_angle = self._max_abs(angle_correction)
                largest_voltage = self._max_abs(voltage_correction)
                step_scale = min(
                    1.0,
                    settings.max_angle_step_rad / largest_angle
                    if largest_angle > 0.0
                    else 1.0,
                    settings.max_voltage_step_pu / largest_voltage
                    if largest_voltage > 0.0
                    else 1.0,
                )
                angle_correction = angle_correction * step_scale
                voltage_correction = voltage_correction * step_scale
                link_correction = link_correction * step_scale
            scale = 1.0
            accepted = False
            current_residual_norm = float(np.linalg.norm(residuals))
            for _ in range(16):
                trial_angles = angles.copy()
                trial_voltages = voltage_magnitudes.copy()
                trial_link_variables = link_variables.copy()
                trial_angles[non_reference] += scale * angle_correction
                trial_voltages[pq_buses] += scale * voltage_correction
                if _unified_links:
                    trial_link_variables += scale * link_correction
                valid_link_state = all(
                    self._valid_unified_link_state(link, state)
                    for link, state in zip(
                        _unified_links or (),
                        trial_link_variables,
                        strict=True,
                    )
                )
                if (
                    np.all(np.isfinite(trial_angles))
                    and np.all(np.isfinite(trial_voltages))
                    and np.all(
                        (trial_voltages >= DEFAULT_NR_MIN_VOLTAGE_PU)
                        & (trial_voltages <= DEFAULT_NR_MAX_VOLTAGE_PU)
                    )
                    and valid_link_state
                ):
                    trial_p, trial_q = self._calculate_power(
                        y_bus, trial_voltages, trial_angles
                    )
                    trial_svc_q, _ = self._svc_injections(
                        svc_controls, trial_voltages, len(buses)
                    )
                    trial_p_specified = p_specified
                    trial_q_specified = q_specified
                    trial_dc_residuals = np.empty(0, dtype=np.float64)
                    if _unified_links:
                        from escapes.solvers._acdc import (
                            converter_injections,
                            evaluate_link_state,
                        )

                        trial_voltage_by_bus = {
                            number: float(trial_voltages[index])
                            for number, index in bus_index.items()
                        }
                        trial_link_evaluations = tuple(
                            evaluate_link_state(
                                link,
                                trial_voltage_by_bus,
                                settings.base_power_mva,
                                (
                                    float(trial_link_variables[index, 0]),
                                    float(trial_link_variables[index, 1]),
                                    float(trial_link_variables[index, 2]),
                                ),
                            )
                            for index, link in enumerate(_unified_links)
                        )
                        trial_results = tuple(
                            item[1] for item in trial_link_evaluations
                        )
                        trial_dc_residuals = np.asarray(
                            [
                                residual
                                for item in trial_link_evaluations
                                for residual in item[2]
                            ],
                            dtype=np.float64,
                        )
                        trial_p_specified = p_specified.copy()
                        trial_q_specified = q_specified.copy()
                        for number, (active_mw, reactive_mvar) in converter_injections(
                            _unified_links, trial_results
                        ).items():
                            index = bus_index[number]
                            trial_p_specified[index] += (
                                active_mw / settings.base_power_mva
                            )
                            trial_q_specified[index] += (
                                reactive_mvar / settings.base_power_mva
                            )
                    trial_residual = np.concatenate(
                        (
                            trial_p_specified[non_reference] - trial_p[non_reference],
                            trial_q_specified[pq_buses]
                            + trial_svc_q[pq_buses]
                            - trial_q[pq_buses],
                            trial_dc_residuals,
                        )
                    )
                    if float(np.linalg.norm(trial_residual)) < current_residual_norm:
                        voltage_magnitudes = trial_voltages
                        angles = trial_angles
                        link_variables = trial_link_variables
                        accepted = True
                        break
                scale *= 0.5
            if not accepted:
                return finish(
                    converged=False,
                    message=(
                        "Newton-Raphson line search could not find a valid "
                        "residual-reducing step"
                    ),
                )
            previous_angle_step_degrees = math.degrees(
                scale * self._max_abs(angle_correction)
            )
            previous_voltage_step_pu = scale * self._max_abs(voltage_correction)

        final_metrics = iteration_metrics[-1]
        return finish(
            converged=False,
            message=f"Newton-Raphson did not converge after {settings.max_iterations} "
            f"iterations; maximum active mismatch is "
            f"{final_metrics.max_active_mismatch_pu * settings.base_power_mva:.6g} MW "
            f"and reactive mismatch is "
            f"{final_metrics.max_reactive_mismatch_pu * settings.base_power_mva:.6g} "
            "MVAr",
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
            low_impedance_threshold_pu=max(
                ZERO_IMPEDANCE_THRESHOLD_PU,
                self._constant_value(constants, "ZMIN", 0.001) * 0.01,
            ),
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
    def _build_sparse_y_bus(
        buses: tuple[ACBus, ...],
        lines: tuple[ACBranch, ...],
        transformers: tuple[Transformer2W, ...],
        bus_index: dict[int, int],
        base_power_mva: float,
        *,
        transformer_tap_overrides: Mapping[UUID, float] | None = None,
        phase_shift_overrides: Mapping[UUID, float] | None = None,
        shunt_power_injections: Mapping[int, float] | None = None,
        fixed_bus_shunts: Mapping[int, tuple[float, float]] | None = None,
    ) -> csr_matrix:
        rows: list[int] = []
        columns: list[int] = []
        values: list[complex] = []
        for branch in (*lines, *transformers):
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
            from_index = bus_index[from_number]
            to_index = bus_index[to_number]
            if from_index == to_index:
                continue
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
            tap_ratio = (
                transformer_tap_overrides.get(branch.uuid, branch.tap_pu)
                if isinstance(branch, Transformer2W)
                and transformer_tap_overrides is not None
                else branch.tap_pu
                if isinstance(branch, Transformer2W)
                else 1.0
            )
            phase_shift = (
                math.radians(
                    phase_shift_overrides.get(branch.uuid, branch.phase_shift_degrees)
                    if phase_shift_overrides is not None
                    else branch.phase_shift_degrees
                )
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
            entries = (
                (
                    from_index,
                    from_index,
                    (series_admittance + charging_admittance) / abs(tap) ** 2,
                ),
                (from_index, to_index, -series_admittance / np.conjugate(tap)),
                (to_index, from_index, -series_admittance / tap),
                (to_index, to_index, series_admittance + charging_admittance),
            )
            for row, column, value in entries:
                rows.append(row)
                columns.append(column)
                values.append(value)
            if isinstance(branch, SeriesCapacitor):
                if branch.from_shunt_status:
                    rows.append(from_index)
                    columns.append(from_index)
                    values.append(
                        complex(
                            branch.from_shunt_conductance,
                            branch.from_shunt_susceptance,
                        )
                    )
                if branch.to_shunt_status:
                    rows.append(to_index)
                    columns.append(to_index)
                    values.append(
                        complex(
                            branch.to_shunt_conductance,
                            branch.to_shunt_susceptance,
                        )
                    )
        for number, (conductance_mw, susceptance_mvar) in (
            fixed_bus_shunts or {}
        ).items():
            index = bus_index.get(number)
            if index is None:
                raise PowerFlowError(f"fixed bus shunt references missing bus {number}")
            if not math.isfinite(conductance_mw) or not math.isfinite(susceptance_mvar):
                raise PowerFlowError(f"fixed bus shunt at bus {number} is non-finite")
            rows.append(index)
            columns.append(index)
            values.append(
                complex(
                    conductance_mw / base_power_mva,
                    susceptance_mvar / base_power_mva,
                )
            )
        for number, reactive_mvar in (shunt_power_injections or {}).items():
            index = bus_index.get(number)
            if index is None:
                raise PowerFlowError(
                    f"shunt power injection references missing bus {number}"
                )
            if not math.isfinite(reactive_mvar):
                raise PowerFlowError(
                    f"shunt power injection at bus {number} is non-finite"
                )
            rows.append(index)
            columns.append(index)
            values.append(1j * reactive_mvar / base_power_mva)
        return coo_matrix(
            (values, (rows, columns)),
            shape=(len(buses), len(buses)),
            dtype=np.complex128,
        ).tocsr()

    @staticmethod
    def _apply_series_compensators(
        lines: tuple[ACBranch, ...],
        transformers: tuple[Transformer2W, ...],
        compensators: tuple[ControllableSeriesCompensator, ...],
    ) -> tuple[tuple[ACBranch, ...], tuple[Transformer2W, ...]]:
        branches: list[ACBranch] = [*lines, *transformers]
        by_terminal: dict[tuple[int, int, str], int] = {}
        for index, branch in enumerate(branches):
            key = (branch.from_bus.number, branch.to_bus.number, branch.circuit)
            by_terminal[key] = index

        for compensator in compensators:
            if compensator.state.strip().upper() == "D":
                continue
            bypassed = compensator.bypass.strip().upper() == "L"
            delta_reactance = (
                0.0 if bypassed else (compensator.initial_reactance or 0.0) / 100.0
            )
            if not math.isfinite(delta_reactance):
                raise PowerFlowError(
                    f"series compensator {compensator.name!r} has non-finite reactance"
                )
            key = (
                compensator.from_bus.number,
                compensator.to_bus.number,
                compensator.circuit,
            )
            reverse_key = (key[1], key[0], key[2])
            branch_index = by_terminal.get(key, by_terminal.get(reverse_key))
            if branch_index is not None:
                branch = branches[branch_index]
                branches[branch_index] = branch.model_copy(
                    update={"reactance_pu": branch.reactance_pu + delta_reactance}
                )
                continue
            branch = Line(
                name=f"{compensator.name}-series",
                from_bus=compensator.from_bus,
                to_bus=compensator.to_bus,
                circuit=compensator.circuit,
                resistance_pu=0.0,
                reactance_pu=delta_reactance,
                base_power=100.0,
                susceptance_base=100.0,
            )
            branch_index = len(branches)
            branches.append(branch)
            by_terminal[key] = branch_index
            by_terminal[reverse_key] = branch_index

        return (
            tuple(
                branch for branch in branches if not isinstance(branch, Transformer2W)
            ),
            tuple(branch for branch in branches if isinstance(branch, Transformer2W)),
        )

    @staticmethod
    def _validate_connectivity(
        buses: tuple[ACBus, ...],
        lines: tuple[ACBranch, ...],
        transformers: tuple[Transformer2W, ...],
        bus_index: dict[int, int],
        reference_indices: int | list[int],
    ) -> None:
        references = (
            [reference_indices]
            if isinstance(reference_indices, int)
            else reference_indices
        )
        adjacency = [set[int]() for _ in buses]
        for branch in (*lines, *transformers):
            from_index = bus_index[branch.from_bus.number]
            to_index = bus_index[branch.to_bus.number]
            adjacency[from_index].add(to_index)
            adjacency[to_index].add(from_index)

        connected = set(references)
        pending = list(references)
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
        y_bus: ComplexArray | csr_matrix,
        voltage_magnitudes: FloatArray,
        angles: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        voltage = voltage_magnitudes * np.exp(1j * angles)
        current = y_bus @ voltage
        complex_power = voltage * np.conjugate(current)
        return complex_power.real.astype(np.float64), complex_power.imag.astype(
            np.float64
        )

    @staticmethod
    def _build_sparse_jacobian(
        y_bus: csr_matrix,
        voltage_magnitudes: FloatArray,
        angles: FloatArray,
        calculated_p: FloatArray,
        calculated_q: FloatArray,
        non_reference: list[int],
        pq_buses: list[int],
    ) -> csr_matrix:
        angle_column = {
            bus_index: column for column, bus_index in enumerate(non_reference)
        }
        voltage_column = {
            bus_index: len(non_reference) + column
            for column, bus_index in enumerate(pq_buses)
        }
        pq_row = {
            bus_index: len(non_reference) + row
            for row, bus_index in enumerate(pq_buses)
        }
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []

        matrix = y_bus.tocsr()
        for active_row, bus_index in enumerate(non_reference):
            voltage_i = voltage_magnitudes[bus_index]
            start, end = matrix.indptr[bus_index : bus_index + 2]
            for position in range(start, end):
                other_index = int(matrix.indices[position])
                admittance = matrix.data[position]
                conductance = float(admittance.real)
                susceptance = float(admittance.imag)
                angle_difference = angles[bus_index] - angles[other_index]

                angle_col = angle_column.get(other_index)
                if angle_col is not None:
                    value = (
                        -calculated_q[bus_index] - susceptance * voltage_i**2
                        if bus_index == other_index
                        else voltage_i
                        * voltage_magnitudes[other_index]
                        * (
                            conductance * math.sin(angle_difference)
                            - susceptance * math.cos(angle_difference)
                        )
                    )
                    rows.append(active_row)
                    columns.append(angle_col)
                    values.append(value)

                voltage_col = voltage_column.get(other_index)
                if voltage_col is not None:
                    value = (
                        calculated_p[bus_index] / voltage_i + conductance * voltage_i
                        if bus_index == other_index
                        else voltage_i
                        * (
                            conductance * math.cos(angle_difference)
                            + susceptance * math.sin(angle_difference)
                        )
                    )
                    rows.append(active_row)
                    columns.append(voltage_col)
                    values.append(value)

                reactive_row = pq_row.get(bus_index)
                if reactive_row is None:
                    continue
                angle_col = angle_column.get(other_index)
                if angle_col is not None:
                    value = (
                        calculated_p[bus_index] - conductance * voltage_i**2
                        if bus_index == other_index
                        else -voltage_i
                        * voltage_magnitudes[other_index]
                        * (
                            conductance * math.cos(angle_difference)
                            + susceptance * math.sin(angle_difference)
                        )
                    )
                    rows.append(reactive_row)
                    columns.append(angle_col)
                    values.append(value)

                voltage_col = voltage_column.get(other_index)
                if voltage_col is not None:
                    value = (
                        calculated_q[bus_index] / voltage_i - susceptance * voltage_i
                        if bus_index == other_index
                        else voltage_i
                        * (
                            conductance * math.sin(angle_difference)
                            - susceptance * math.cos(angle_difference)
                        )
                    )
                    rows.append(reactive_row)
                    columns.append(voltage_col)
                    values.append(value)

        state_size = len(non_reference) + len(pq_buses)
        return coo_matrix(
            (values, (rows, columns)),
            shape=(state_size, state_size),
            dtype=np.float64,
        ).tocsr()

    @staticmethod
    def _valid_unified_link_state(link: LCCLink, state: FloatArray) -> bool:
        from escapes.solvers._acdc import valid_link_variables

        return valid_link_variables(link, state)

    @classmethod
    def _augment_unified_jacobian(
        cls,
        ac_jacobian: csr_matrix,
        links: tuple[LCCLink, ...],
        link_variables: FloatArray,
        voltage_magnitudes: FloatArray,
        buses: tuple[ACBus, ...],
        bus_index: dict[int, int],
        non_reference: list[int],
        pq_buses: list[int],
        base_power_mva: float,
    ) -> csr_matrix:
        from escapes.solvers._acdc import (
            converter_injections,
            evaluate_link_state,
        )

        angle_count = len(non_reference)
        ac_state_size = angle_count + len(pq_buses)
        dc_state_size = 3 * len(links)
        voltage_column = {
            bus_index_value: angle_count + column
            for column, bus_index_value in enumerate(pq_buses)
        }
        active_row = {
            bus_index_value: row for row, bus_index_value in enumerate(non_reference)
        }
        reactive_row = {
            bus_index_value: angle_count + row
            for row, bus_index_value in enumerate(pq_buses)
        }
        voltage_by_bus = {
            number: float(voltage_magnitudes[index])
            for number, index in bus_index.items()
        }
        ac_voltage_rows: list[int] = []
        ac_voltage_columns: list[int] = []
        ac_voltage_values: list[float] = []
        ac_dc_rows: list[int] = []
        ac_dc_columns: list[int] = []
        ac_dc_values: list[float] = []
        dc_ac_rows: list[int] = []
        dc_ac_columns: list[int] = []
        dc_ac_values: list[float] = []
        dc_dc_rows: list[int] = []
        dc_dc_columns: list[int] = []
        dc_dc_values: list[float] = []

        for link_index, link in enumerate(links):
            state = link_variables[link_index]
            dc_row_offset = 3 * link_index
            dc_column_offset = 3 * link_index
            terminal_numbers = tuple(
                dict.fromkeys((link.rectifier.bus.number, link.inverter.bus.number))
            )
            variables: list[tuple[str, int | None, int | None, float, float]] = [
                (
                    "voltage",
                    number,
                    None,
                    voltage_by_bus[number],
                    max(abs(voltage_by_bus[number]) * 1e-6, 1e-7),
                )
                for number in terminal_numbers
            ]
            variables.extend(
                (
                    "dc",
                    None,
                    variable_index,
                    float(state[variable_index]),
                    max(abs(float(state[variable_index])) * 1e-6, 1e-7)
                    if variable_index == 0
                    else 1e-4,
                )
                for variable_index in range(3)
            )

            def evaluate(
                trial_state: FloatArray,
                trial_voltages: dict[int, float],
            ) -> tuple[tuple[float, ...], dict[int, tuple[float, float]]]:
                _, result, residuals = evaluate_link_state(
                    link,
                    trial_voltages,
                    base_power_mva,
                    (
                        float(trial_state[0]),
                        float(trial_state[1]),
                        float(trial_state[2]),
                    ),
                )
                return residuals, converter_injections((link,), (result,))

            for kind, bus_number, variable_index, _, step in variables:
                positive_state = state.copy()
                negative_state = state.copy()
                positive_voltages = voltage_by_bus.copy()
                negative_voltages = voltage_by_bus.copy()
                if kind == "voltage":
                    assert bus_number is not None
                    positive_voltages[bus_number] += step
                    negative_voltages[bus_number] -= step
                else:
                    assert variable_index is not None
                    positive_state[variable_index] += step
                    negative_state[variable_index] -= step
                positive_residuals, positive_injections = evaluate(
                    positive_state, positive_voltages
                )
                negative_residuals, negative_injections = evaluate(
                    negative_state, negative_voltages
                )
                residual_derivatives = tuple(
                    (positive - negative) / (2.0 * step)
                    for positive, negative in zip(
                        positive_residuals, negative_residuals, strict=True
                    )
                )
                injection_derivatives = {
                    number: tuple(
                        (
                            positive_injections.get(number, (0.0, 0.0))[component]
                            - negative_injections.get(number, (0.0, 0.0))[component]
                        )
                        / (2.0 * step)
                        for component in range(2)
                    )
                    for number in terminal_numbers
                }

                if kind == "voltage":
                    assert bus_number is not None
                    local_bus_index = bus_index[bus_number]
                    column = voltage_column.get(local_bus_index)
                    for injection_bus, (
                        active_derivative,
                        reactive_derivative,
                    ) in injection_derivatives.items():
                        injection_index = bus_index[injection_bus]
                        p_row = active_row.get(injection_index)
                        q_row = reactive_row.get(injection_index)
                        if column is not None and p_row is not None:
                            ac_voltage_rows.append(p_row)
                            ac_voltage_columns.append(column)
                            ac_voltage_values.append(
                                -active_derivative / base_power_mva
                            )
                        if column is not None and q_row is not None:
                            ac_voltage_rows.append(q_row)
                            ac_voltage_columns.append(column)
                            ac_voltage_values.append(
                                -reactive_derivative / base_power_mva
                            )
                    if column is not None:
                        for residual_index, derivative in enumerate(
                            residual_derivatives
                        ):
                            dc_ac_rows.append(dc_row_offset + residual_index)
                            dc_ac_columns.append(column)
                            dc_ac_values.append(derivative)
                else:
                    assert variable_index is not None
                    column = dc_column_offset + variable_index
                    for injection_bus, (
                        active_derivative,
                        reactive_derivative,
                    ) in injection_derivatives.items():
                        injection_index = bus_index[injection_bus]
                        p_row = active_row.get(injection_index)
                        q_row = reactive_row.get(injection_index)
                        if p_row is not None:
                            ac_dc_rows.append(p_row)
                            ac_dc_columns.append(column)
                            ac_dc_values.append(-active_derivative / base_power_mva)
                        if q_row is not None:
                            ac_dc_rows.append(q_row)
                            ac_dc_columns.append(column)
                            ac_dc_values.append(-reactive_derivative / base_power_mva)
                    for residual_index, derivative in enumerate(residual_derivatives):
                        dc_dc_rows.append(dc_row_offset + residual_index)
                        dc_dc_columns.append(column)
                        dc_dc_values.append(derivative)

        ac_voltage_matrix = coo_matrix(
            (ac_voltage_values, (ac_voltage_rows, ac_voltage_columns)),
            shape=(ac_state_size, ac_state_size),
            dtype=np.float64,
        ).tocsr()
        ac_dc_matrix = coo_matrix(
            (ac_dc_values, (ac_dc_rows, ac_dc_columns)),
            shape=(ac_state_size, dc_state_size),
            dtype=np.float64,
        ).tocsr()
        dc_ac_matrix = coo_matrix(
            (dc_ac_values, (dc_ac_rows, dc_ac_columns)),
            shape=(dc_state_size, ac_state_size),
            dtype=np.float64,
        ).tocsr()
        dc_dc_matrix = coo_matrix(
            (dc_dc_values, (dc_dc_rows, dc_dc_columns)),
            shape=(dc_state_size, dc_state_size),
            dtype=np.float64,
        ).tocsr()
        return bmat(
            [
                [ac_jacobian + ac_voltage_matrix, ac_dc_matrix],
                [dc_ac_matrix, dc_dc_matrix],
            ],
            format="csr",
            dtype=np.float64,
        )

    @staticmethod
    def _svc_injections(
        controls: list[_SVCControl],
        voltage_magnitudes: FloatArray,
        bus_count: int,
    ) -> tuple[FloatArray, dict[tuple[int, int], float]]:
        injections = np.zeros(bus_count, dtype=np.float64)
        derivatives: dict[tuple[int, int], float] = {}
        for control in controls:
            control_voltage = float(voltage_magnitudes[control.controlled_bus_index])
            device_voltage = float(voltage_magnitudes[control.bus_index])
            # At a limit the SVC is a fixed susceptance at its own terminal.
            lower = control.minimum_reactive_pu * device_voltage**2
            upper = control.maximum_reactive_pu * device_voltage**2
            if lower > upper:
                raise PowerFlowError(
                    "static VAR compensator has inconsistent reactive limits"
                )
            if control.mode == "I":
                reactive_pu = (
                    (control.reference_voltage_pu - control_voltage)
                    * device_voltage
                    / control.slope
                )
                derivative_control = -device_voltage / control.slope
                derivative_device = (
                    control.reference_voltage_pu - control_voltage
                ) / control.slope
            else:
                reactive_pu = (
                    control.reference_voltage_pu - control_voltage
                ) / control.slope
                derivative_control = -1.0 / control.slope
                derivative_device = 0.0
            if reactive_pu < lower:
                reactive_pu = lower
                derivative_control = 0.0
                derivative_device = 2.0 * control.minimum_reactive_pu * device_voltage
            elif reactive_pu > upper:
                reactive_pu = upper
                derivative_control = 0.0
                derivative_device = 2.0 * control.maximum_reactive_pu * device_voltage
            injections[control.bus_index] += reactive_pu
            control_key = (control.bus_index, control.controlled_bus_index)
            if derivative_control:
                derivatives[control_key] = (
                    derivatives.get(control_key, 0.0) + derivative_control
                )
            if derivative_device:
                device_key = (control.bus_index, control.bus_index)
                derivatives[device_key] = (
                    derivatives.get(device_key, 0.0) + derivative_device
                )
        return injections, derivatives

    @staticmethod
    def _svc_jacobian(
        derivatives: dict[tuple[int, int], float],
        non_reference: list[int],
        pq_buses: list[int],
        shape: tuple[int, int],
    ) -> csr_matrix:
        reactive_row = {
            bus: len(non_reference) + row for row, bus in enumerate(pq_buses)
        }
        voltage_column = {
            bus: len(non_reference) + column for column, bus in enumerate(pq_buses)
        }
        entries = [
            (
                reactive_row[svc_bus],
                voltage_column[voltage_bus],
                -derivative,
            )
            for (svc_bus, voltage_bus), derivative in derivatives.items()
            if svc_bus in reactive_row and voltage_bus in voltage_column
        ]
        if not entries:
            return csr_matrix(shape, dtype=np.float64)
        rows, columns, values = zip(*entries, strict=True)
        return coo_matrix(
            (values, (rows, columns)),
            shape=shape,
            dtype=np.float64,
        ).tocsr()

    @classmethod
    def _warm_start_angles(
        cls,
        y_bus: csr_matrix,
        voltage_magnitudes: FloatArray,
        angles: FloatArray,
        active_power_specified: FloatArray,
        non_reference: list[int],
        pq_buses: list[int],
    ) -> FloatArray:
        """Improve parsed voltage angles by matching active-power injections."""
        for _ in range(24):
            calculated_p, calculated_q = cls._calculate_power(
                y_bus, voltage_magnitudes, angles
            )
            mismatch = (
                active_power_specified[non_reference] - calculated_p[non_reference]
            )
            if not mismatch.size or np.max(np.abs(mismatch)) <= 0.1:
                break
            jacobian = cls._build_sparse_jacobian(
                y_bus,
                voltage_magnitudes,
                angles,
                calculated_p,
                calculated_q,
                non_reference,
                pq_buses,
            )[: len(non_reference), : len(non_reference)]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    step = np.asarray(spsolve(jacobian, mismatch), dtype=np.float64)
            except (MatrixRankWarning, RuntimeError, ValueError):
                break
            if not np.all(np.isfinite(step)):
                break

            current_norm = float(np.linalg.norm(mismatch))
            scale = 1.0
            accepted = False
            for _ in range(8):
                trial_angles = angles.copy()
                trial_angles[non_reference] += scale * step
                trial_p, _ = cls._calculate_power(
                    y_bus, voltage_magnitudes, trial_angles
                )
                trial_mismatch = (
                    active_power_specified[non_reference] - trial_p[non_reference]
                )
                if float(np.linalg.norm(trial_mismatch)) < current_norm:
                    angles = trial_angles
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                break
        return angles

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
        lines: tuple[ACBranch, ...],
        transformers: tuple[Transformer2W, ...],
        transformer_tap_overrides: Mapping[UUID, float] | None = None,
        phase_shift_overrides: Mapping[UUID, float] | None = None,
        *,
        original_buses: tuple[ACBus, ...] | None = None,
        reported_buses: tuple[ACBus, ...] | None = None,
        bus_index: dict[int, int] | None = None,
    ) -> ACPFResult:
        original_buses = original_buses or buses
        bus_index = bus_index or {bus.number: index for index, bus in enumerate(buses)}
        representative_numbers = {buses[index].number for index in range(len(buses))}
        reported_buses = reported_buses or original_buses

        def build_bus_result(bus: ACBus) -> ACBusPowerFlowResult:
            reduced_index = bus_index.get(bus.number)
            if reduced_index is None:
                return ACBusPowerFlowResult(
                    number=bus.number,
                    name=bus.name,
                    bus_type=bus.bus_type,
                    voltage_magnitude_pu=bus.voltage_pu,
                    voltage_angle_degrees=bus.angle_degrees,
                    active_power_injection_pu=0.0,
                    reactive_power_injection_pu=0.0,
                    active_mismatch_pu=None,
                    reactive_mismatch_pu=None,
                    representative_bus=bus.number,
                )
            is_representative = bus.number in representative_numbers
            return ACBusPowerFlowResult(
                number=bus.number,
                name=bus.name,
                bus_type=(
                    final_bus_types[reduced_index]
                    if is_representative
                    else bus.bus_type
                ),
                voltage_magnitude_pu=float(voltage_magnitudes[reduced_index]),
                voltage_angle_degrees=math.degrees(float(angles[reduced_index])),
                active_power_injection_pu=(
                    float(calculated_p[reduced_index]) if is_representative else 0.0
                ),
                reactive_power_injection_pu=(
                    float(calculated_q[reduced_index]) if is_representative else 0.0
                ),
                active_mismatch_pu=(
                    float(p_specified[reduced_index] - calculated_p[reduced_index])
                    if is_representative
                    and final_bus_types[reduced_index]
                    not in (ACBusTypes.REF, ACBusTypes.SLACK)
                    else None
                ),
                reactive_mismatch_pu=(
                    float(q_specified[reduced_index] - calculated_q[reduced_index])
                    if is_representative
                    and final_bus_types[reduced_index] == ACBusTypes.PQ
                    else None
                ),
                representative_bus=buses[reduced_index].number,
                collapsed=bus.number != buses[reduced_index].number,
            )

        bus_results = tuple(build_bus_result(bus) for bus in reported_buses)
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
            lines,
            voltage,
            bus_index,
            settings.base_power_mva,
            transformer_tap_overrides or {},
            phase_shift_overrides or {},
        )
        transformer_results = NewtonRaphsonACPF._build_branch_results(
            transformers,
            voltage,
            bus_index,
            settings.base_power_mva,
            transformer_tap_overrides or {},
            phase_shift_overrides or {},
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
    def _initial_state_for_reduced_bus(
        original_buses: tuple[ACBus, ...],
        members: tuple[int, ...],
        representative_index: int,
        initial_bus_state: Mapping[int, tuple[float, float]] | None,
    ) -> tuple[float, float]:
        if initial_bus_state is None:
            raise ValueError("initial_bus_state is required")
        for index in (representative_index, *members):
            number = original_buses[index].number
            if number in initial_bus_state:
                return initial_bus_state[number]
        representative = original_buses[representative_index]
        return representative.voltage_pu, representative.angle_degrees

    @staticmethod
    def _build_branch_results(
        branches: tuple[ACBranch, ...],
        voltage: ComplexArray,
        bus_index: dict[int, int],
        base_power_mva: float,
        transformer_tap_overrides: Mapping[UUID, float] | None = None,
        phase_shift_overrides: Mapping[UUID, float] | None = None,
    ) -> tuple[ACBranchPowerFlowResult, ...]:
        results = []
        for branch in branches:
            from_index = bus_index[branch.from_bus.number]
            to_index = bus_index[branch.to_bus.number]
            if from_index == to_index:
                continue
            impedance = complex(branch.resistance_pu, branch.reactance_pu)
            if impedance == 0j:
                raise PowerFlowError(
                    f"branch {branch.name!r} has zero series impedance"
                )
            series_admittance = 1.0 / impedance
            charging_admittance = (
                0.5j * branch.susceptance * branch.susceptance_base / base_power_mva
            )
            is_transformer = isinstance(branch, Transformer2W)
            is_phase_shifter = isinstance(branch, PhaseShiftingTransformer)
            tap_ratio = (
                (transformer_tap_overrides or {}).get(branch.uuid, branch.tap_pu)
                if is_transformer
                else 1.0
            )
            phase_shift = (
                math.radians(
                    (phase_shift_overrides or {}).get(
                        branch.uuid, branch.phase_shift_degrees
                    )
                )
                if is_phase_shifter
                else 0.0
            )
            tap = tap_ratio * np.exp(1j * phase_shift)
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
                    tap_pu=tap_ratio if is_transformer else None,
                    phase_shift_degrees=(
                        math.degrees(phase_shift) if is_phase_shifter else None
                    ),
                )
            )
        return tuple(results)

    @staticmethod
    def _max_abs(values: FloatArray) -> float:
        return float(np.max(np.abs(values))) if values.size else 0.0
