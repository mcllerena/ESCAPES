"""Fast-decoupled AC power-flow solver."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from escapes.constants import (
    DEFAULT_NR_MAX_VOLTAGE_PU,
    DEFAULT_NR_MIN_VOLTAGE_PU,
)
from escapes.models.network_reduction import reduce_low_impedance_branches
from escapes.models.static import (
    ACBranch,
    ACBus,
    ACBusTypes,
    ControllableSeriesCompensator,
    Generator,
    Line,
    Load,
    SeriesCapacitor,
    StaticVARCompensator,
    Transformer2W,
    TransformerControl,
)
from escapes.printing import (
    IterationTablePrinter,
    print_maximum_bus_mismatches,
)
from escapes.solvers._acdc import LCCLink
from escapes.solvers._shunts import switched_shunt_injections
from escapes.solvers.nr import (
    ACPFResult,
    NewtonRaphsonACPF,
    NewtonRaphsonIteration,
    PowerFlowError,
    _SVCControl,
)
from escapes.system import PowerFlowCase

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class FastDecoupledIteration(NewtonRaphsonIteration):
    """Iteration state and normalized mismatch values for fast-decoupled NR."""

    max_p_over_v_before_update_pu: float
    max_q_over_v_before_update_pu: float


@dataclass(frozen=True)
class FastDecoupledResult(ACPFResult):
    """Converged fast-decoupled result with method-specific iteration data."""

    iterations: tuple[FastDecoupledIteration, ...]
    p_angle_iterations: int
    q_voltage_iterations: int


class FastDecoupledNewtonRaphsonACPF(NewtonRaphsonACPF):
    """Solve an AC power flow using the fast-decoupled Newton-Raphson method.

    The solver uses the same available case constants, options, tolerances, and
    result format as :class:`NewtonRaphsonACPF`. Its B' and B'' matrices are
    formed once and factored through reduced linear solves each cycle.
    """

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
    ) -> FastDecoupledResult:
        """Solve ``system`` without modifying its input components."""
        if _unified_links:
            raise PowerFlowError(
                "the fast-decoupled solver does not support unified AC/DC links"
            )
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
        original_buses = buses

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
        controlled_branch_ids = frozenset(
            control.transformer.uuid
            for control in system.get_components(TransformerControl)
            if control.available and control.transformer is not None
        )
        reduction = reduce_low_impedance_branches(
            original_buses,
            (*lines, *transformers),
            threshold_pu=settings.low_impedance_threshold_pu,
            controlled_branch_ids=controlled_branch_ids,
        )
        buses = reduction.buses
        bus_index = reduction.bus_number_to_reduced_index
        reference_indices = [
            index
            for index, bus in enumerate(buses)
            if bus.bus_type in (ACBusTypes.REF, ACBusTypes.SLACK)
        ]
        if len(reference_indices) != 1:
            raise PowerFlowError(
                "expected exactly one system reference bus after network reduction, "
                f"found {len(reference_indices)}"
            )
        y_bus = self._build_sparse_y_bus(
            buses,
            lines,
            transformers,
            bus_index,
            settings.base_power_mva,
            transformer_tap_overrides=transformer_tap_overrides,
            phase_shift_overrides=phase_shift_overrides,
            shunt_power_injections=(
                switched_shunt_injections(system)
                if shunt_power_injections is None
                else shunt_power_injections
            ),
            fixed_bus_shunts={
                bus.number: (bus.shunt_conductance, bus.shunt_susceptance)
                for bus in original_buses
                if bus.shunt_status
            },
        )
        self._validate_connectivity(
            buses, lines, transformers, bus_index, reference_indices[0]
        )
        b_prime, b_double_prime = self._build_fast_decoupled_matrices(
            lines,
            transformers,
            buses,
            bus_index,
            len(buses),
            settings.base_power_mva,
            transformer_tap_overrides=transformer_tap_overrides,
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
            if buses[index].bus_type == ACBusTypes.PQ and abs(slope) > 1e-12:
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
        if initial_bus_state:
            unknown_buses = set(initial_bus_state).difference(bus_index)
            if unknown_buses:
                raise PowerFlowError(
                    f"initial bus state references missing buses: "
                    f"{sorted(unknown_buses)}"
                )
            initial_states = tuple(
                self._initial_state_for_reduced_bus(
                    original_buses,
                    reduction.members[index],
                    reduction.representative_indices[index],
                    initial_bus_state,
                )
                for index in range(len(buses))
            )
            voltage_magnitudes = np.array(
                [state[0] for state in initial_states], dtype=np.float64
            )
            angles = np.radians(
                np.array([state[1] for state in initial_states], dtype=np.float64)
            )
        else:
            voltage_magnitudes = np.array(
                [
                    1.0
                    if settings.flat_start and bus.bus_type == ACBusTypes.PQ
                    else bus.voltage_pu
                    for bus in buses
                ],
                dtype=np.float64,
            )
            angles = np.radians(
                np.array(
                    [
                        0.0 if settings.flat_start else bus.angle_degrees
                        for bus in buses
                    ],
                    dtype=np.float64,
                )
            )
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
                p_specified,
                non_reference,
                pq_buses,
            )
        self._validate_initial_state(buses, voltage_magnitudes, angles)

        active_tolerance_pu = settings.active_tolerance_mw / settings.base_power_mva
        reactive_tolerance_pu = (
            settings.reactive_tolerance_mvar / settings.base_power_mva
        )
        q_limit_events: list[str] = []
        iteration_metrics: list[FastDecoupledIteration] = []
        common_iteration_metrics: list[NewtonRaphsonIteration] = []
        p_angle_iterations = 0
        q_voltage_iterations = 0
        svc_q_by_bus = np.zeros(len(buses), dtype=np.float64)
        svc_derivatives: dict[tuple[int, int], float] = {}

        def evaluate_power() -> tuple[FloatArray, FloatArray]:
            nonlocal svc_q_by_bus, svc_derivatives
            calculated_p, calculated_q = self._calculate_power(
                y_bus, voltage_magnitudes, angles
            )
            svc_q_by_bus, svc_derivatives = self._svc_injections(
                svc_controls, voltage_magnitudes, len(buses)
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
            return calculated_p, calculated_q

        def mismatches(
            calculated_p: FloatArray, calculated_q: FloatArray
        ) -> tuple[FloatArray, FloatArray, float, float, FloatArray]:
            active = p_specified[non_reference] - calculated_p[non_reference]
            reactive = (
                q_specified[pq_buses] + svc_q_by_bus[pq_buses] - calculated_q[pq_buses]
            )
            maximum_active = self._max_abs(active)
            maximum_reactive = self._max_abs(reactive)
            residuals = np.concatenate((active, reactive))
            if not all(
                math.isfinite(value) for value in (maximum_active, maximum_reactive)
            ):
                raise PowerFlowError("power mismatches became non-finite")
            return active, reactive, maximum_active, maximum_reactive, residuals

        def record_iteration(
            iteration: int,
            calculated_p: FloatArray,
            calculated_q: FloatArray,
            p_over_v: float,
            q_over_v: float,
            angle_step_degrees: float,
            voltage_step_pu: float,
        ) -> FastDecoupledIteration:
            active, reactive, maximum_active, maximum_reactive, residuals = mismatches(
                calculated_p, calculated_q
            )
            residual_inf = self._max_abs(residuals)
            residual_l2 = float(np.linalg.norm(residuals))
            if not math.isfinite(residual_l2):
                raise PowerFlowError("power residuals became non-finite")
            return FastDecoupledIteration(
                iteration=iteration,
                max_active_mismatch_pu=maximum_active,
                max_reactive_mismatch_pu=maximum_reactive,
                residual_inf_pu=residual_inf,
                residual_l2_pu=residual_l2,
                max_angle_step_degrees=angle_step_degrees,
                max_voltage_step_pu=voltage_step_pu,
                max_p_over_v_before_update_pu=p_over_v,
                max_q_over_v_before_update_pu=q_over_v,
            )

        def build_result() -> FastDecoupledResult:
            base_result = self._build_result(
                buses,
                voltage_magnitudes,
                angles,
                calculated_p,
                calculated_q,
                p_specified,
                q_specified + svc_q_by_bus,
                final_bus_types,
                settings,
                common_iteration_metrics,
                q_limit_events,
                generators,
                loads,
                lines,
                transformers,
                transformer_tap_overrides or {},
                phase_shift_overrides or {},
                original_buses=original_buses,
                reported_buses=original_buses,
                bus_index=bus_index,
            )
            return FastDecoupledResult(
                settings=base_result.settings,
                buses=base_result.buses,
                generators=base_result.generators,
                lines=base_result.lines,
                transformers=base_result.transformers,
                iterations=tuple(iteration_metrics),
                q_limit_events=base_result.q_limit_events,
                p_angle_iterations=p_angle_iterations,
                q_voltage_iterations=q_voltage_iterations,
            )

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

        def finish(*, converged: bool, message: str) -> FastDecoupledResult:
            result = build_result()
            if self._print_iterations:
                print_maximum_bus_mismatches(
                    result.buses,
                    base_power_mva=settings.base_power_mva,
                )
            return replace(result, converged=converged, message=message)

        calculated_p, calculated_q = evaluate_power()
        active, reactive, max_active, max_reactive, _ = mismatches(
            calculated_p, calculated_q
        )
        initial_p_over_v = self._max_abs(active / voltage_magnitudes[non_reference])
        initial_q_over_v = self._max_abs(reactive / voltage_magnitudes[pq_buses])
        initial_iteration = record_iteration(
            0,
            calculated_p,
            calculated_q,
            initial_p_over_v,
            initial_q_over_v,
            0.0,
            0.0,
        )
        iteration_metrics.append(initial_iteration)
        common_iteration_metrics.append(initial_iteration)
        if printer is not None:
            printer.row(initial_iteration)

        if max_active <= active_tolerance_pu and max_reactive <= reactive_tolerance_pu:
            return finish(converged=True, message="")

        previous_active = max_active
        previous_reactive = max_reactive
        for cycle in range(1, settings.max_iterations + 1):
            p_mismatches = p_specified[non_reference] - calculated_p[non_reference]
            p_over_v = self._max_abs(p_mismatches / voltage_magnitudes[non_reference])
            angle_corrections = np.zeros(len(non_reference), dtype=np.float64)
            if self._max_abs(p_mismatches) > active_tolerance_pu:
                p_rhs = p_mismatches / voltage_magnitudes[non_reference]
                reduced_b_prime = b_prime[np.ix_(non_reference, non_reference)]
                try:
                    angle_corrections = np.linalg.solve(reduced_b_prime, p_rhs)
                except np.linalg.LinAlgError as exc:
                    raise PowerFlowError(
                        "Fast-decoupled B' matrix is singular; check network "
                        "connectivity and branch reactances"
                    ) from exc
            if settings.step_limits:
                angle_corrections = np.clip(
                    angle_corrections,
                    -settings.max_angle_step_rad,
                    settings.max_angle_step_rad,
                )
            angles[non_reference] += angle_corrections
            self._validate_iterate(buses, voltage_magnitudes, angles)
            angle_step_degrees = math.degrees(self._max_abs(angle_corrections))

            calculated_p, calculated_q = evaluate_power()
            q_mismatches = (
                q_specified[pq_buses] + svc_q_by_bus[pq_buses] - calculated_q[pq_buses]
            )
            q_over_v = self._max_abs(q_mismatches / voltage_magnitudes[pq_buses])
            voltage_corrections = np.zeros(len(pq_buses), dtype=np.float64)
            if self._max_abs(q_mismatches) > reactive_tolerance_pu:
                q_rhs = q_mismatches / voltage_magnitudes[pq_buses]
                if svc_controls:
                    state_size = len(non_reference) + len(pq_buses)
                    q_jacobian = self._build_sparse_jacobian(
                        y_bus,
                        voltage_magnitudes,
                        angles,
                        calculated_p,
                        calculated_q,
                        non_reference,
                        pq_buses,
                    )
                    svc_jacobian = self._svc_jacobian(
                        svc_derivatives,
                        non_reference,
                        pq_buses,
                        (state_size, state_size),
                    )
                    q_voltage_jacobian = (
                        q_jacobian[len(non_reference) :, len(non_reference) :]
                        + svc_jacobian[len(non_reference) :, len(non_reference) :]
                    )
                    reduced_b_double_prime = (
                        q_voltage_jacobian.toarray()
                        / voltage_magnitudes[pq_buses, np.newaxis]
                    )
                else:
                    reduced_b_double_prime = b_double_prime[np.ix_(pq_buses, pq_buses)]
                try:
                    voltage_corrections = np.linalg.solve(reduced_b_double_prime, q_rhs)
                except np.linalg.LinAlgError as exc:
                    raise PowerFlowError(
                        "Fast-decoupled B'' matrix is singular; check network "
                        "connectivity and bus types"
                    ) from exc
            if settings.step_limits:
                voltage_corrections = np.clip(
                    voltage_corrections,
                    -settings.max_voltage_step_pu,
                    settings.max_voltage_step_pu,
                )
            voltage_scale = 1.0
            if self._max_abs(q_mismatches) > reactive_tolerance_pu:
                accepted_voltage_step = False
                best_trial_norm = math.inf
                for _ in range(16):
                    trial_voltages = voltage_magnitudes.copy()
                    trial_voltages[pq_buses] += voltage_scale * voltage_corrections
                    if np.all(np.isfinite(trial_voltages)) and np.all(
                        (trial_voltages >= DEFAULT_NR_MIN_VOLTAGE_PU)
                        & (trial_voltages <= DEFAULT_NR_MAX_VOLTAGE_PU)
                    ):
                        _, trial_q = self._calculate_power(
                            y_bus, trial_voltages, angles
                        )
                        trial_svc_q, _ = self._svc_injections(
                            svc_controls, trial_voltages, len(buses)
                        )
                        trial_q_mismatches = (
                            q_specified[pq_buses]
                            + trial_svc_q[pq_buses]
                            - trial_q[pq_buses]
                        )
                        trial_norm = float(np.linalg.norm(trial_q_mismatches))
                        best_trial_norm = min(best_trial_norm, trial_norm)
                        if trial_norm < float(np.linalg.norm(q_mismatches)):
                            voltage_magnitudes = trial_voltages
                            accepted_voltage_step = True
                            break
                    voltage_scale *= 0.5
                if not accepted_voltage_step:
                    calculated_p, calculated_q = evaluate_power()
                    return finish(
                        converged=False,
                        message=(
                            "Fast-decoupled reactive update could not reduce the "
                            f"reactive mismatch at cycle {cycle}; current norm is "
                            f"{float(np.linalg.norm(q_mismatches)):.6g}, best "
                            f"trial norm is {best_trial_norm:.6g}, and correction "
                            f"magnitude is {self._max_abs(voltage_corrections):.6g}"
                        ),
                    )
            self._validate_iterate(buses, voltage_magnitudes, angles)
            voltage_step_pu = voltage_scale * self._max_abs(voltage_corrections)

            calculated_p, calculated_q = evaluate_power()
            iteration = record_iteration(
                cycle,
                calculated_p,
                calculated_q,
                p_over_v,
                q_over_v,
                angle_step_degrees,
                voltage_step_pu,
            )
            iteration_metrics.append(iteration)
            common_iteration_metrics.append(iteration)
            if printer is not None:
                printer.row(iteration)
            _, _, max_active, max_reactive, _ = mismatches(calculated_p, calculated_q)
            p_angle_iterations += 1
            q_voltage_iterations += 1
            if (
                max_active <= active_tolerance_pu
                and max_reactive <= reactive_tolerance_pu
            ):
                return finish(converged=True, message="")
            previous_active = max_active
            previous_reactive = max_reactive

        return finish(
            converged=False,
            message=(
                f"Fast-decoupled Newton-Raphson did not converge after "
                f"{settings.max_iterations} cycles; maximum active mismatch is "
                f"{previous_active * settings.base_power_mva:.6g} MW and reactive "
                f"mismatch is {previous_reactive * settings.base_power_mva:.6g} MVAr"
            ),
        )

    @staticmethod
    def _build_fast_decoupled_matrices(
        lines: tuple[ACBranch, ...],
        transformers: tuple[Transformer2W, ...],
        buses: tuple[ACBus, ...],
        bus_index: dict[int, int],
        bus_count: int,
        base_power_mva: float,
        *,
        transformer_tap_overrides: Mapping[UUID, float] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Build conventional B' and B'' matrices, omitting phase-shift coupling."""
        b_prime = np.zeros((bus_count, bus_count), dtype=np.float64)
        y_for_b_double_prime = np.zeros((bus_count, bus_count), dtype=np.complex128)
        for branch in (*lines, *transformers):
            from_index = bus_index[branch.from_bus.number]
            to_index = bus_index[branch.to_bus.number]
            if from_index == to_index:
                continue
            if branch.reactance_pu == 0:
                raise PowerFlowError(
                    f"branch {branch.name!r} has zero reactance; B' cannot be formed"
                )

            tap_ratio = (
                transformer_tap_overrides.get(branch.uuid, branch.tap_pu)
                if isinstance(branch, Transformer2W)
                and transformer_tap_overrides is not None
                else branch.tap_pu
                if isinstance(branch, Transformer2W)
                else 1.0
            )
            series_susceptance = 1.0 / branch.reactance_pu
            b_prime[from_index, from_index] += series_susceptance / tap_ratio**2
            b_prime[to_index, to_index] += series_susceptance
            b_prime[from_index, to_index] -= series_susceptance / tap_ratio
            b_prime[to_index, from_index] -= series_susceptance / tap_ratio

            impedance = complex(branch.resistance_pu, branch.reactance_pu)
            series_admittance = 1.0 / impedance
            charging_admittance = (
                0.5j * branch.susceptance * branch.susceptance_base / base_power_mva
            )
            y_ff = (series_admittance + charging_admittance) / tap_ratio**2
            y_ft = -series_admittance / tap_ratio
            y_tf = -series_admittance / tap_ratio
            y_tt = series_admittance + charging_admittance
            y_for_b_double_prime[from_index, from_index] += y_ff
            y_for_b_double_prime[from_index, to_index] += y_ft
            y_for_b_double_prime[to_index, from_index] += y_tf
            y_for_b_double_prime[to_index, to_index] += y_tt

        b_double_prime = -y_for_b_double_prime.imag
        for bus in buses:
            if bus.shunt_status:
                index = bus_index[bus.number]
                b_double_prime[index, index] -= bus.shunt_susceptance / base_power_mva
        return b_prime, b_double_prime
