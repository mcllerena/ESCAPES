"""Fast-decoupled AC power-flow solver."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Generator,
    Line,
    Load,
    Transformer2W,
)
from escapes.printing import (
    print_iteration_history,
    print_maximum_bus_mismatches,
)
from escapes.solvers.nr import (
    ACPFResult,
    NewtonRaphsonACPF,
    NewtonRaphsonIteration,
    PowerFlowConvergenceError,
    PowerFlowError,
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

    def solve(self, system: PowerFlowCase) -> FastDecoupledResult:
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
        b_prime, b_double_prime = self._build_fast_decoupled_matrices(
            lines,
            transformers,
            bus_index,
            len(buses),
            settings.base_power_mva,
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
        q_limit_events: list[str] = []
        iteration_metrics: list[FastDecoupledIteration] = []
        common_iteration_metrics: list[NewtonRaphsonIteration] = []
        p_angle_iterations = 0
        q_voltage_iterations = 0

        def evaluate_power() -> tuple[FloatArray, FloatArray]:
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
            return calculated_p, calculated_q

        def mismatches(
            calculated_p: FloatArray, calculated_q: FloatArray
        ) -> tuple[FloatArray, FloatArray, float, float, FloatArray]:
            active = p_specified[non_reference] - calculated_p[non_reference]
            reactive = q_specified[pq_buses] - calculated_q[pq_buses]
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
                q_specified,
                final_bus_types,
                settings,
                common_iteration_metrics,
                q_limit_events,
                generators,
                loads,
                lines,
                transformers,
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

        if max_active <= active_tolerance_pu and max_reactive <= reactive_tolerance_pu:
            result = build_result()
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
            q_mismatches = q_specified[pq_buses] - calculated_q[pq_buses]
            q_over_v = self._max_abs(q_mismatches / voltage_magnitudes[pq_buses])
            voltage_corrections = np.zeros(len(pq_buses), dtype=np.float64)
            if self._max_abs(q_mismatches) > reactive_tolerance_pu:
                q_rhs = q_mismatches / voltage_magnitudes[pq_buses]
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
            voltage_magnitudes[pq_buses] += voltage_corrections
            self._validate_iterate(buses, voltage_magnitudes, angles)
            voltage_step_pu = self._max_abs(voltage_corrections)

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
            _, _, max_active, max_reactive, _ = mismatches(calculated_p, calculated_q)
            p_angle_iterations += 1
            q_voltage_iterations += 1
            if (
                max_active <= active_tolerance_pu
                and max_reactive <= reactive_tolerance_pu
            ):
                result = build_result()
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
            previous_active = max_active
            previous_reactive = max_reactive

        if self._print_iterations:
            print_iteration_history(
                iteration_metrics,
                solver_name=type(self).__name__,
                base_power_mva=settings.base_power_mva,
            )
        raise PowerFlowConvergenceError(
            f"Fast-decoupled Newton-Raphson did not converge after "
            f"{settings.max_iterations} cycles; maximum active mismatch is "
            f"{previous_active * settings.base_power_mva:.6g} MW and reactive "
            f"mismatch is {previous_reactive * settings.base_power_mva:.6g} MVAr"
        )

    @staticmethod
    def _build_fast_decoupled_matrices(
        lines: tuple[Line, ...],
        transformers: tuple[Transformer2W, ...],
        bus_index: dict[int, int],
        bus_count: int,
        base_power_mva: float,
    ) -> tuple[FloatArray, FloatArray]:
        """Build conventional B' and B'' matrices, omitting phase-shift coupling."""
        b_prime = np.zeros((bus_count, bus_count), dtype=np.float64)
        y_for_b_double_prime = np.zeros((bus_count, bus_count), dtype=np.complex128)
        for branch in (*lines, *transformers):
            if branch.reactance_pu == 0:
                raise PowerFlowError(
                    f"branch {branch.name!r} has zero reactance; B' cannot be formed"
                )

            from_index = bus_index[branch.from_bus.number]
            to_index = bus_index[branch.to_bus.number]
            tap_ratio = branch.tap_pu if isinstance(branch, Transformer2W) else 1.0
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
        return b_prime, b_double_prime
