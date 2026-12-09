"""Unified Newton-Raphson AC/DC power flow for LCC links."""

from __future__ import annotations

import math
from collections.abc import Mapping

from escapes.constants import DEFAULT_NR_TOLERANCE_PU
from escapes.solvers._acdc import (
    ACDCIteration,
    ACDCPowerFlowResult,
    ACSolveFailedError,
    ControlOverrides,
    LCCLink,
    OuterIterationPrinter,
    build_control_overrides,
    build_lcc_links,
    bus_state_from_result,
    converter_injections,
    enforce_link_limits,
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


class UnifiedACDCNewtonRaphson:
    """Solve AC bus and LCC terminal equations in one sparse Newton system."""

    def __init__(
        self,
        *,
        max_iterations: int = 30,
        tolerance: float = DEFAULT_NR_TOLERANCE_PU,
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
        self._max_iterations = max_iterations
        self._print_iterations = print_iterations
        # Inner Newton solves stay silent; one outer-iteration table is printed.
        self._ac_solver = NewtonRaphsonACPF(
            max_iterations=max_iterations,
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
            enabled=self._print_iterations, first_iteration=1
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
            method="unified",
            message=message,
            printer=self._printer,
        )

    def _solve_loop(self, system: PowerFlowCase) -> ACDCPowerFlowResult:
        links = build_lcc_links(system)
        overrides = self._overrides
        history = self._history
        previous_result: ACPFResult | None = None
        previous_injections: Mapping[int, tuple[float, float]] = {}

        for iteration in range(1, self._max_iterations + 1):
            ac_result = self._solve_ac(
                system,
                links,
                overrides,
                initial_bus_state=(
                    bus_state_from_result(previous_result)
                    if previous_result is not None
                    else None
                ),
            )
            self._record(ac_result)
            voltage_state = voltage_state_from_result(ac_result)
            links, limits_changed = enforce_link_limits(
                links, voltage_state, ac_result.settings.base_power_mva
            )
            solved_links = tuple(
                solve_link(link, voltage_state, ac_result.settings.base_power_mva)
                for link in links
            )
            lcc_results = tuple(item[1] for item in solved_links)
            injections = converter_injections(links, lcc_results)
            voltage_change = (
                _voltage_change(previous_result, ac_result)
                if previous_result is not None
                else 0.0
            )
            injection_change = _injection_change(previous_injections, injections)
            controls_changed = (
                update_control_overrides(system, ac_result, overrides) or limits_changed
            )
            history.append(
                ACDCIteration(
                    iteration=iteration,
                    max_voltage_change_pu=voltage_change,
                    max_converter_injection_change_mw=injection_change,
                    controls_changed=controls_changed,
                )
            )
            if not controls_changed:
                self._printer.finish(ac_result)
                return ACDCPowerFlowResult(
                    ac_result=ac_result,
                    lcc_results=lcc_results,
                    shunts=shunt_results(system, ac_result, overrides),
                    iterations=tuple(history),
                    method="unified",
                )
            previous_result = ac_result
            previous_injections = injections

        return self._nonconverged(
            system,
            f"unified AC/DC controls did not settle after "
            f"{self._max_iterations} iterations",
        )

    def _record(self, result: ACPFResult) -> None:
        self._ac_results.append(result)
        self._printer.add(result)

    def _solve_ac(
        self,
        system: PowerFlowCase,
        links: tuple[LCCLink, ...],
        overrides: ControlOverrides,
        *,
        initial_bus_state: Mapping[int, tuple[float, float]] | None = None,
    ) -> ACPFResult:
        result = self._ac_solver.solve(
            system,
            initial_bus_state=initial_bus_state,
            transformer_tap_overrides=overrides.transformer_taps,
            phase_shift_overrides=overrides.phase_shifts,
            shunt_power_injections=shunt_injections_by_bus(system, overrides),
            _unified_links=links,
        )
        if not isinstance(result, ACPFResult):
            raise TypeError("the unified AC subsolver returned an unexpected result")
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
            abs(
                current.get(bus, (0.0, 0.0))[component]
                - previous.get(bus, (0.0, 0.0))[component]
            )
            for bus in previous.keys() | current.keys()
            for component in range(2)
        ),
        default=0.0,
    )
