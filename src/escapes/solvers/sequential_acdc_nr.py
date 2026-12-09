"""Sequential AC/DC Newton-Raphson power flow for LCC links."""

from __future__ import annotations

import math
from collections.abc import Mapping

from escapes.constants import DEFAULT_NR_TOLERANCE_PU
from escapes.models.static import ACBus
from escapes.solvers._acdc import (
    ACDCIteration,
    ACDCPowerFlowResult,
    ACSolveFailedError,
    ControlOverrides,
    OuterIterationPrinter,
    build_control_overrides,
    build_lcc_links,
    bus_state_from_result,
    converter_injections,
    nonconverged_acdc_result,
    shunt_injections_by_bus,
    shunt_results,
    solve_link,
    update_control_overrides,
    voltage_state_from_result,
)
from escapes.solvers.nr import (
    ACPFResult,
    NewtonRaphsonACPF,
)
from escapes.system import PowerFlowCase


class SequentialACDCNewtonRaphson:
    """Alternate AC Newton-Raphson solves with LCC terminal control solves.

    PWF converter controls and NTW DCLINK control type 3 are translated into
    terminal setpoints. Bridge counts, transformer ratios/taps, and physical
    commutation reactances are included in each converter characteristic.
    """

    def __init__(
        self,
        *,
        max_iterations: int = 30,
        tolerance: float = DEFAULT_NR_TOLERANCE_PU,
        ac_max_iterations: int | None = None,
        active_tolerance_mw: float | None = None,
        reactive_tolerance_mvar: float | None = None,
        print_iterations: bool = False,
        warm_start: bool = True,
    ) -> None:
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations <= 0
        ):
            raise ValueError("max_iterations must be a positive integer")
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be a positive finite number")
        if ac_max_iterations is not None and (
            isinstance(ac_max_iterations, bool)
            or not isinstance(ac_max_iterations, int)
            or ac_max_iterations < 0
        ):
            raise ValueError("ac_max_iterations must be a non-negative integer")
        if not isinstance(print_iterations, bool):
            raise TypeError("print_iterations must be a bool")
        if not isinstance(warm_start, bool):
            raise TypeError("warm_start must be a bool")
        self._max_iterations = max_iterations
        self._tolerance = tolerance
        self._print_iterations = print_iterations
        # Inner AC solves stay silent; one outer-iteration table is printed.
        self._ac_solver = NewtonRaphsonACPF(
            max_iterations=ac_max_iterations,
            tolerance=tolerance,
            active_tolerance_mw=active_tolerance_mw,
            reactive_tolerance_mvar=reactive_tolerance_mvar,
            print_iterations=False,
            warm_start=warm_start,
            approach="ac",
        )

    def solve(self, system: PowerFlowCase) -> ACDCPowerFlowResult:
        """Solve ``system``; a run that does not converge has ``converged=False``."""
        self._ac_results: list[ACPFResult] = []
        self._printer = OuterIterationPrinter(
            enabled=self._print_iterations, first_iteration=0
        )
        self._history: list[ACDCIteration] = []
        self._overrides = build_control_overrides(system)
        try:
            return self._solve_loop(system)
        except ACSolveFailedError as failure:
            self._record(failure.result)
            return self._nonconverged(system, failure.result.message)

    def _nonconverged(self, system: PowerFlowCase, message: str) -> ACDCPowerFlowResult:
        return nonconverged_acdc_result(
            system,
            ac_results=self._ac_results,
            history=self._history,
            overrides=self._overrides,
            method="sequential",
            message=message,
            printer=self._printer,
        )

    def _solve_loop(self, system: PowerFlowCase) -> ACDCPowerFlowResult:
        links = build_lcc_links(system)
        overrides = self._overrides
        initial_injections: Mapping[int, tuple[float, float]] = {}
        if links:
            # Solve the DC links at the case voltages first: an AC solve without
            # converter injections is a different, often infeasible, operating point.
            case_voltages = {
                bus.number: bus.voltage_pu
                for bus in system.get_components(ACBus)
                if bus.available
            }
            base_power_mva = self._ac_solver._resolve_settings(system).base_power_mva
            initial_injections = converter_injections(
                links,
                tuple(
                    solve_link(link, case_voltages, base_power_mva)[1] for link in links
                ),
            )
        ac_result = self._solve_ac(
            system,
            overrides,
            additional_power_injections=initial_injections,
        )
        history = self._history
        self._record(ac_result)
        previous_injections: Mapping[int, tuple[float, float]] = initial_injections
        base_power_mva = ac_result.settings.base_power_mva

        if not links:
            history.append(
                ACDCIteration(
                    iteration=0,
                    max_voltage_change_pu=0.0,
                    max_converter_injection_change_mw=0.0,
                    controls_changed=False,
                )
            )
            self._printer.finish(ac_result)
            return ACDCPowerFlowResult(
                ac_result=ac_result,
                lcc_results=(),
                shunts=shunt_results(system, ac_result, overrides),
                iterations=tuple(history),
                method="sequential",
            )

        for iteration in range(1, self._max_iterations + 1):
            solved_links = tuple(
                solve_link(link, voltage_state_from_result(ac_result), base_power_mva)
                for link in links
            )
            link_results = tuple(item[1] for item in solved_links)
            injections = converter_injections(links, link_results)
            next_ac_result = self._solve_ac(
                system,
                overrides,
                additional_power_injections=injections,
                initial_bus_state=bus_state_from_result(ac_result),
            )
            self._record(next_ac_result)
            voltage_change = _voltage_change(ac_result, next_ac_result)
            injection_change = _injection_change(previous_injections, injections)
            controls_changed = update_control_overrides(
                system, next_ac_result, overrides
            )
            history.append(
                ACDCIteration(
                    iteration=iteration,
                    max_voltage_change_pu=voltage_change,
                    max_converter_injection_change_mw=injection_change,
                    controls_changed=controls_changed,
                )
            )
            if (
                voltage_change <= self._tolerance
                and injection_change <= self._tolerance * base_power_mva
                and not controls_changed
            ):
                final_links = tuple(
                    solve_link(
                        link,
                        voltage_state_from_result(next_ac_result),
                        base_power_mva,
                    )
                    for link in links
                )
                self._printer.finish(next_ac_result)
                return ACDCPowerFlowResult(
                    ac_result=next_ac_result,
                    lcc_results=tuple(item[1] for item in final_links),
                    shunts=shunt_results(system, next_ac_result, overrides),
                    iterations=tuple(history),
                    method="sequential",
                )
            ac_result = next_ac_result
            previous_injections = injections

        return self._nonconverged(
            system,
            f"sequential AC/DC power flow did not converge after "
            f"{self._max_iterations} iterations",
        )

    def _record(self, result: ACPFResult) -> None:
        self._ac_results.append(result)
        self._printer.add(result)

    def _solve_ac(
        self,
        system: PowerFlowCase,
        overrides: ControlOverrides,
        *,
        additional_power_injections: Mapping[int, tuple[float, float]] | None = None,
        initial_bus_state: Mapping[int, tuple[float, float]] | None = None,
    ) -> ACPFResult:
        result = self._ac_solver.solve(
            system,
            additional_power_injections=additional_power_injections,
            initial_bus_state=initial_bus_state,
            transformer_tap_overrides=overrides.transformer_taps,
            phase_shift_overrides=overrides.phase_shifts,
            shunt_power_injections=shunt_injections_by_bus(system, overrides),
        )
        if not isinstance(result, ACPFResult):
            raise TypeError("the sequential AC subsolver returned an unexpected result")
        if not result.converged:
            raise ACSolveFailedError(result)
        return result


def _voltage_change(previous: ACPFResult, current: ACPFResult) -> float:
    previous_buses = previous.buses_by_number
    return max(
        (
            abs(
                bus.voltage_magnitude_pu
                - previous_buses[bus.number].voltage_magnitude_pu
            )
            for bus in current.buses
        ),
        default=0.0,
    )


def _injection_change(
    previous: Mapping[int, tuple[float, float]],
    current: Mapping[int, tuple[float, float]],
) -> float:
    return max(
        (
            max(
                abs(current.get(bus, (0.0, 0.0))[0] - previous.get(bus, (0.0, 0.0))[0]),
                abs(current.get(bus, (0.0, 0.0))[1] - previous.get(bus, (0.0, 0.0))[1]),
            )
            for bus in previous.keys() | current.keys()
        ),
        default=0.0,
    )
