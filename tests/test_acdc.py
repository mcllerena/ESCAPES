"""Tests for shared LCC AC/DC equations and control updates."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from escapes import load_system
from escapes.models.static import (
    ACBus,
    BusShuntBank,
    ConverterControl,
    ConverterStation,
    DCBus,
    DCLineData,
    LineShuntBank,
    LTCTransformer,
    PhaseShiftingTransformer,
    SwitchedShunt,
    TransformerControl,
    TwoTerminalLCCLine,
)
from escapes.solvers import (
    FastDecoupledNewtonRaphsonACPF,
    NewtonRaphsonACPF,
    PowerFlowError,
)
from escapes.solvers._acdc import (
    _controlled_side,
    _current_setpoint_ka,
    _dc_terminal_voltage,
    _network_adjacency,
    _reactive_factor,
    _step_allowed,
    build_control_overrides,
    build_lcc_links,
    converter_injections,
    enforce_link_limits,
    evaluate_link_state,
    initial_link_variables,
    seeded_link_variables,
    shunt_injections_by_bus,
    shunt_results,
    solve_link,
    solve_link_with_limits,
    update_control_overrides,
    valid_link_variables,
)
from escapes.solvers.sequential_acdc_nr import SequentialACDCNewtonRaphson
from escapes.solvers.unified_acdc_nr import (
    UnifiedACDCNewtonRaphson,
    _injection_change,
    _voltage_change,
)
from escapes.system import PowerFlowCase

_PWF_FIXTURES = Path(__file__).parent / "data" / "pwf"
_NTW_FIXTURE = Path(__file__).parent / "data" / "ntw" / "case01_flow.ntw"


def _lcc_case(
    *,
    rectifier_control_type: str = "P",
    rectifier_setpoint: float | None = 20.0,
    inverter_control_type: str = "V",
    inverter_setpoint: float | None = 600.0,
    resistance: float = 1.0,
) -> tuple[PowerFlowCase, TwoTerminalLCCLine]:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    rectifier_dc_bus = DCBus(number=9001, name="Test rectifier DC bus")
    inverter_dc_bus = DCBus(number=9002, name="Test inverter DC bus")
    dc_line_data = DCLineData(name="Test DC line data", number=9001, voltage=600.0)
    system.add_components(rectifier_dc_bus, inverter_dc_bus, dc_line_data)

    rectifier = ConverterStation(
        name="Test rectifier",
        number=9001,
        ac_bus=buses[3],
        dc_bus=rectifier_dc_bus,
        mode="R",
        bridges=2,
        current=1000.0,
        commutation_reactance=1.0,
        secondary_voltage=230.0,
        transformer_power=100.0,
    )
    inverter = ConverterStation(
        name="Test inverter",
        number=9002,
        ac_bus=buses[4],
        dc_bus=inverter_dc_bus,
        mode="I",
        bridges=2,
        current=1000.0,
        commutation_reactance=1.0,
        secondary_voltage=230.0,
        transformer_power=100.0,
    )
    rectifier_control = ConverterControl(
        name="Test rectifier control",
        converter=rectifier,
        converter_control_type=rectifier_control_type,
        specified_value=rectifier_setpoint,
        converter_angle=15.0,
        min_converter_angle=0.0,
        max_converter_angle=90.0,
    )
    inverter_control = ConverterControl(
        name="Test inverter control",
        converter=inverter,
        converter_control_type=inverter_control_type,
        specified_value=inverter_setpoint,
        converter_angle=15.0,
        min_converter_angle=0.0,
        max_converter_angle=90.0,
    )
    system.add_components(rectifier, inverter, rectifier_control, inverter_control)
    line = TwoTerminalLCCLine(
        name="Test LCC link",
        from_bus=rectifier_dc_bus,
        to_bus=inverter_dc_bus,
        resistance=resistance,
        line_data=dc_line_data,
        rectifier=rectifier,
        inverter=inverter,
        rectifier_control=rectifier_control,
        inverter_control=inverter_control,
    )
    system.add_components(line)
    return system, line


def test_build_lcc_links_maps_pwf_terminal_data() -> None:
    system, _ = _lcc_case()

    (link,) = build_lcc_links(system)

    assert link.rectifier.bus.number == 3
    assert link.inverter.bus.number == 4
    assert link.rectifier.control_type == "P"
    assert link.inverter.control_type == "V"
    assert link.nominal_voltage_kv == pytest.approx(600.0)
    assert link.rectifier.transformer_ratio == pytest.approx(1.0)
    assert link.rectifier.reactance_ohm == pytest.approx(5.29)


def test_build_lcc_links_uses_dc_reference_bus_and_maps_current_control() -> None:
    system, line = _lcc_case()
    line.rectifier.dc_bus.bus_type = 1
    line.rectifier.dc_bus.voltage = 600.0
    line.inverter_control.converter_control_type = "C"
    line.inverter_control.specified_value = 1200.0

    (link,) = build_lcc_links(system)

    assert link.rectifier.control_type == "V"
    assert link.rectifier.specified_value == pytest.approx(600.0)
    assert link.inverter.control_type == "I"
    assert link.inverter.specified_value == pytest.approx(1.2)


def test_normal_pwf_dc_link_does_not_apply_reduced_voltage_tap() -> None:
    system, line = _lcc_case()
    line.rectifier_control.tap_reduced_voltage_mode = 1.237

    (link,) = build_lcc_links(system)

    assert link.rectifier.tap_pu == pytest.approx(1.0)


def test_himvar_pwf_mode_uses_himvar_tap() -> None:
    system, line = _lcc_case()
    line.line_data.himvar_mode = "H"
    line.rectifier_control.tap_himvar_mode = "975"
    line.inverter_control.tap_himvar_mode = "975"

    (link,) = build_lcc_links(system)

    assert link.rectifier.tap_pu == pytest.approx(0.975)


@pytest.mark.parametrize(
    ("mode", "tap", "message"),
    [
        ("H", None, "missing its HiMVAr-mode tap"),
        ("H", "invalid", "invalid HiMVAr-mode tap"),
        ("X", "1.0", "unsupported HiMVAr mode"),
    ],
)
def test_invalid_pwf_dc_link_tap_modes_are_rejected(
    mode: str, tap: str | None, message: str
) -> None:
    system, line = _lcc_case()
    line.line_data.himvar_mode = mode
    line.rectifier_control.tap_himvar_mode = tap
    line.inverter_control.tap_himvar_mode = tap

    with pytest.raises(PowerFlowError, match=message):
        build_lcc_links(system)


def test_build_lcc_links_rejects_dc_reference_bus_without_voltage() -> None:
    system, line = _lcc_case()
    line.rectifier.dc_bus.bus_type = 1

    with pytest.raises(PowerFlowError, match="type-1 DC bus without a voltage"):
        build_lcc_links(system)


def test_pwf_in_service_links_exclude_disabled_dc_link_data() -> None:
    system = load_system(_PWF_FIXTURES / "case01_flow.pwf")

    links = build_lcc_links(system)

    assert len(links) == 15
    assert all(
        link.component.line_data is None or link.component.line_data.available
        for link in links
    )


def test_lcc_line_requires_complete_dc_bus_or_ntw_terminals() -> None:
    with pytest.raises(ValidationError, match="DC bus endpoints or NTW"):
        TwoTerminalLCCLine(name="Missing terminals", resistance=1.0)
    with pytest.raises(ValidationError, match="from_bus and to_bus"):
        TwoTerminalLCCLine(
            name="Incomplete bus pair",
            from_bus=DCBus(number=9001, name="Only one terminal"),
            resistance=1.0,
        )


def test_build_lcc_links_skips_unavailable_line_before_validating_data() -> None:
    system, line = _lcc_case()
    line.available = False
    line.rectifier_control = None

    assert build_lcc_links(system) == ()


@pytest.mark.parametrize(
    ("invalid_data", "message"),
    [
        ("controls", "missing converter terminal or control data"),
        ("voltage", "no positive nominal voltage"),
        ("resistance", "invalid resistance"),
        ("rating", "invalid transformer ratings"),
        ("control", "unsupported control type"),
    ],
)
def test_build_lcc_links_rejects_invalid_pwf_data(
    invalid_data: str, message: str
) -> None:
    system, line = _lcc_case()
    if invalid_data == "controls":
        line.rectifier_control = None
    elif invalid_data == "voltage":
        line.line_data.voltage = 0.0
    elif invalid_data == "resistance":
        line.resistance = -1.0
    elif invalid_data == "rating":
        line.rectifier.transformer_power = 0.0
    else:
        line.rectifier_control.converter_control_type = "Q"

    with pytest.raises(PowerFlowError, match=message):
        build_lcc_links(system)


def test_build_lcc_links_normalizes_converter_angles_and_rejects_bad_terminal() -> None:
    system, line = _lcc_case()
    line.rectifier_control.converter_angle = 0.0
    line.rectifier_control.min_converter_angle = 0.0
    line.rectifier_control.max_converter_angle = 0.0
    line.inverter_control.converter_angle = 10.0
    line.inverter_control.min_converter_angle = 10.0
    line.inverter_control.max_converter_angle = 10.0

    links = build_lcc_links(system)

    assert links[0].rectifier.max_angle_degrees == 90.0
    assert links[0].inverter.max_angle_degrees == pytest.approx(10.000001)
    line.rectifier.mode = "X"
    with pytest.raises(PowerFlowError, match="unsupported terminal mode"):
        build_lcc_links(system)


def test_build_lcc_links_rejects_missing_setpoint_and_invalid_tap() -> None:
    system, line = _lcc_case()
    line.rectifier_control.specified_value = None

    with pytest.raises(PowerFlowError, match="missing its control setpoint"):
        build_lcc_links(system)

    line.rectifier_control.specified_value = 20.0
    line.line_data.himvar_mode = "H"
    line.rectifier_control.tap_himvar_mode = "0.0"
    with pytest.raises(PowerFlowError, match="invalid electrical parameters"):
        build_lcc_links(system)


def test_current_setpoint_without_station_rating_is_used_as_ka() -> None:
    system, _ = _lcc_case()
    (link,) = build_lcc_links(system)
    current_control = replace(
        link.rectifier,
        control_type="I",
        specified_value=1.25,
        rated_current_a=None,
    )

    assert _current_setpoint_ka(current_control) == pytest.approx(1.25)


def test_build_lcc_links_maps_ntw_terminals() -> None:
    system = load_system(_NTW_FIXTURE)

    links = build_lcc_links(system)

    available_links = sum(
        line.available for line in system.get_components(TwoTerminalLCCLine)
    )
    assert len(links) == available_links
    assert len(links) < 17
    assert all(link.rectifier.control_type == "P" for link in links)
    assert all(link.inverter.control_type == "V" for link in links)
    assert all(link.nominal_voltage_kv > 0 for link in links)


def test_build_lcc_links_rejects_unsupported_ntw_control_type() -> None:
    system = load_system(_NTW_FIXTURE)
    line = next(system.get_components(TwoTerminalLCCLine))
    line.ntw_dclink = line.ntw_dclink.model_copy(update={"control_type": 2})

    with pytest.raises(PowerFlowError, match="unsupported control type"):
        build_lcc_links(system)


def test_solve_link_returns_terminal_results_and_bus_injections() -> None:
    system, _ = _lcc_case()
    (link,) = build_lcc_links(system)

    state, result = solve_link(link, {3: 1.0, 4: 1.0}, 100.0)
    injections = converter_injections((link,), (result,))

    assert state.current_ka > 0
    assert result.rectifier_power_mw == pytest.approx(20.0, rel=1e-5)
    assert result.rectifier_voltage_kv - result.inverter_voltage_kv == pytest.approx(
        result.dc_loss_mw / result.current_ka
    )
    assert injections[3][0] == pytest.approx(-result.rectifier_power_mw)
    assert injections[4][0] == pytest.approx(result.inverter_power_mw)
    assert injections[3][1] == pytest.approx(-result.rectifier_reactive_power_mvar)


def test_inverter_terminal_voltage_subtracts_commutation_drop() -> None:
    system, _ = _lcc_case()
    (link,) = build_lcc_links(system)
    current_ka = 0.75
    extinction_angle = 20.0
    tap = 1.05
    commutation_drop = (
        3.0 / math.pi * link.inverter.bridges * link.inverter.reactance_ohm * current_ka
    )
    no_load_voltage = (
        3.0
        * math.sqrt(2.0)
        / math.pi
        * link.inverter.bridges
        * link.inverter.bus.base_voltage_kv
        * link.inverter.transformer_ratio
        / tap
        * math.cos(math.radians(extinction_angle))
    )

    inverter_voltage = _dc_terminal_voltage(
        link.inverter, 1.0, current_ka, extinction_angle, tap
    )

    assert inverter_voltage == pytest.approx(no_load_voltage - commutation_drop)


def test_dc_power_and_current_mismatches_use_common_per_unit_bases() -> None:
    system, line = _lcc_case(
        rectifier_control_type="P",
        inverter_control_type="I",
        inverter_setpoint=1.0,
    )
    (link,) = build_lcc_links(system)
    voltage_by_bus = {
        link.rectifier.bus.number: 1.0,
        link.inverter.bus.number: 1.0,
    }

    state, _, residuals = evaluate_link_state(
        link, voltage_by_bus, 100.0, (0.75, 15.0, 15.0)
    )

    assert residuals[1] == pytest.approx(
        (state.rectifier_voltage_kv * state.current_ka - 20.0) / 100.0
    )
    assert residuals[2] == pytest.approx(
        (state.current_ka - 1.0) / (100.0 / link.nominal_voltage_kv)
    )


def test_lcc_state_rejects_missing_or_nonpositive_terminal_states() -> None:
    system, _ = _lcc_case()
    (link,) = build_lcc_links(system)
    initial = initial_link_variables(link)

    with pytest.raises(PowerFlowError, match="unsolved bus"):
        evaluate_link_state(link, {3: 1.0}, 100.0, initial)
    with pytest.raises(PowerFlowError, match="nonpositive terminal state"):
        evaluate_link_state(link, {3: 1.0, 4: 0.0}, 100.0, initial)
    with pytest.raises(PowerFlowError, match="positive"):
        solve_link(link, {3: 1.0, 4: 1.0}, 0.0)
    with pytest.raises(PowerFlowError, match="unsolved bus"):
        solve_link(link, {3: 1.0}, 100.0)
    with pytest.raises(PowerFlowError, match="nonpositive AC terminal voltage"):
        solve_link(link, {3: 0.0, 4: 1.0}, 100.0)


def test_lcc_current_control_accepts_amp_setpoint() -> None:
    system, _ = _lcc_case(
        rectifier_control_type="I",
        rectifier_setpoint=1000.0,
        inverter_control_type="V",
    )
    (link,) = build_lcc_links(system)

    state, _ = solve_link(link, {3: 1.0, 4: 1.0}, 100.0)

    assert state.current_ka == pytest.approx(1.0, abs=1e-5)


def test_lcc_initial_current_uses_two_power_setpoints() -> None:
    system, _ = _lcc_case(
        rectifier_setpoint=600.0,
        inverter_control_type="P",
        inverter_setpoint=599.0,
    )
    (link,) = build_lcc_links(system)

    assert initial_link_variables(link)[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("setpoint", "message"),
    [
        (0.0, "invalid current setpoint"),
        (1_000_000.0, "outside its rated-current range"),
    ],
)
def test_lcc_current_control_rejects_invalid_setpoints(
    setpoint: float, message: str
) -> None:
    system, _ = _lcc_case(
        rectifier_control_type="I",
        rectifier_setpoint=setpoint,
    )
    (link,) = build_lcc_links(system)

    with pytest.raises(PowerFlowError, match=message):
        solve_link(link, {3: 1.0, 4: 1.0}, 100.0)


def test_lcc_solver_reports_unattainable_power_setpoint() -> None:
    system, line = _lcc_case(rectifier_setpoint=10_000.0)
    (link,) = build_lcc_links(system)

    with pytest.raises(PowerFlowError, match="controls did not converge"):
        solve_link(link, {3: 1.0, 4: 1.0}, 100.0)


def test_lcc_fixed_angle_control_residual_is_evaluated() -> None:
    system, _ = _lcc_case(inverter_control_type="F", inverter_setpoint=None)
    (link,) = build_lcc_links(system)

    _, _, residuals = evaluate_link_state(
        link, {3: 1.0, 4: 1.0}, 100.0, (0.1, 15.0, 15.0)
    )

    assert residuals[2] == pytest.approx(0.0)


def test_lcc_terminal_voltage_requires_a_valid_ac_base_voltage() -> None:
    system, _ = _lcc_case()
    (link,) = build_lcc_links(system)
    link.rectifier.bus.base_voltage_kv = None

    with pytest.raises(PowerFlowError, match="no positive base voltage"):
        evaluate_link_state(link, {3: 1.0, 4: 1.0}, 100.0, (0.1, 15.0, 15.0))


def test_fast_decoupled_rejects_unified_dc_link_hook() -> None:
    system, _ = _lcc_case()
    links = build_lcc_links(system)

    with pytest.raises(PowerFlowError, match="does not support unified AC/DC links"):
        FastDecoupledNewtonRaphsonACPF().solve(system, _unified_links=links)


def test_sequential_approach_couples_lcc_and_ac_solutions() -> None:
    system, _ = _lcc_case()

    result = NewtonRaphsonACPF(approach="sequential").solve(system)

    assert result.method == "sequential"
    assert len(result.lcc_results) == 1
    assert result.lcc_results[0].rectifier_power_mw == pytest.approx(20.0, rel=1e-4)
    assert result.iteration_count > 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": 0},
        {"max_iterations": True},
        {"tolerance": 0.0},
        {"ac_max_iterations": -1},
        {"print_iterations": 1},
        {"warm_start": 1},
    ],
)
def test_sequential_solver_rejects_invalid_options(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        SequentialACDCNewtonRaphson(**kwargs)


def test_sequential_solver_flags_exhausted_coupling_iterations() -> None:
    system, _ = _lcc_case()

    result = SequentialACDCNewtonRaphson(max_iterations=1).solve(system)

    assert not result.converged
    assert "did not converge" in result.message
    assert result.lcc_results == ()


def test_sequential_solver_flags_non_converged_ac_subproblem() -> None:
    system, _ = _lcc_case()

    result = SequentialACDCNewtonRaphson(ac_max_iterations=0).solve(system)

    assert not result.converged
    assert "Newton-Raphson did not converge" in result.message
    assert not result.ac_result.converged


def test_sequential_solver_rejects_non_ac_subsolver_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    solver = SequentialACDCNewtonRaphson()
    overrides = build_control_overrides(system)
    monkeypatch.setattr(solver._ac_solver, "solve", lambda *args, **kwargs: object())

    with pytest.raises(TypeError, match="unexpected result"):
        solver._solve_ac(system, overrides)


def test_unified_solver_supports_ac_only_systems_and_validates_options() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")

    result = UnifiedACDCNewtonRaphson().solve(system)

    assert result.method == "unified"
    assert result.lcc_results == ()
    assert result.iteration_count == 1
    with pytest.raises(ValueError, match="positive integer"):
        UnifiedACDCNewtonRaphson(max_iterations=0)
    with pytest.raises(ValueError, match="positive finite"):
        UnifiedACDCNewtonRaphson(tolerance=float("inf"))


def test_unified_solver_rejects_non_ac_subsolver_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    solver = UnifiedACDCNewtonRaphson()
    overrides = build_control_overrides(system)
    monkeypatch.setattr(solver._ac_solver, "solve", lambda *args, **kwargs: object())

    with pytest.raises(TypeError, match="unexpected result"):
        solver._solve_ac(system, (), overrides)


def test_unified_solver_reports_controls_that_do_not_settle() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    buses[4].min_voltage_pu = 2.0
    buses[4].max_voltage_pu = 2.5
    system.add_components(
        LTCTransformer(
            name="Unsettled LTC",
            from_bus=buses[3],
            to_bus=buses[4],
            resistance_pu=0.01,
            reactance_pu=0.1,
            min_tap_pu=0.9,
            max_tap_pu=1.1,
            controlled_bus=buses[4],
        )
    )

    result = UnifiedACDCNewtonRaphson(max_iterations=1).solve(system)

    assert not result.converged
    assert "controls did not settle" in result.message


def test_unified_convergence_metrics_compare_bus_and_injection_states() -> None:
    ac_result = NewtonRaphsonACPF().solve(load_system(_PWF_FIXTURES / "d_9nodes.pwf"))

    assert _voltage_change(ac_result, ac_result) == 0.0
    assert _injection_change({}, {}) == 0.0
    assert _injection_change({3: (1.0, 2.0)}, {3: (2.0, 1.0)}) == 1.0


def test_control_overrides_step_ltc_phase_and_switched_shunt_controls() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    controlled_bus = buses[4]
    controlled_bus.min_voltage_pu = 2.0
    controlled_bus.max_voltage_pu = 2.5

    ltc = LTCTransformer(
        name="Test LTC",
        from_bus=buses[3],
        to_bus=controlled_bus,
        resistance_pu=0.01,
        reactance_pu=0.1,
        tap_pu=1.0,
        min_tap_pu=0.9,
        max_tap_pu=1.1,
        number_of_taps=10,
        controlled_bus=controlled_bus,
    )
    phase_transformer = PhaseShiftingTransformer(
        name="Test phase shifter",
        from_bus=buses[3],
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        phase_shift_degrees=0.0,
    )
    phase_control = TransformerControl(
        name="Test phase control",
        from_bus=buses[3],
        to_bus=buses[4],
        transformer=phase_transformer,
        phase_control_type="P",
        min_phase_shift=-10.0,
        max_phase_shift=10.0,
    )
    bank = BusShuntBank(
        name="Test bank",
        bank_number=1,
        reactive_power_per_unit=10.0,
        total_units=2,
    )
    shunt = SwitchedShunt(
        name="Test switched shunt",
        from_bus=buses[3],
        control_mode="D",
        min_voltage=2.0,
        max_voltage=2.5,
        banks=[bank],
    )
    system.add_components(bank, ltc, phase_transformer, phase_control, shunt)
    overrides = build_control_overrides(system)
    ac_result = NewtonRaphsonACPF().solve(system)
    phase_flow = next(
        item for item in ac_result.transformers if item.name == phase_transformer.name
    )
    phase_control.specified_value = (
        phase_flow.active_power_from_pu * ac_result.settings.base_power_mva + 10.0
    )

    assert shunt_injections_by_bus(system, overrides)[buses[3].number] == 0.0
    assert update_control_overrides(system, ac_result, overrides)
    assert overrides.transformer_taps[ltc.uuid] == pytest.approx(0.98)
    assert overrides.phase_shifts[phase_transformer.uuid] != 0.0
    assert overrides.switched_shunts[shunt.uuid] == pytest.approx(10.0)

    assert update_control_overrides(system, ac_result, overrides)
    assert overrides.switched_shunts[shunt.uuid] == pytest.approx(20.0)
    overrides.transformer_taps[ltc.uuid] = ltc.min_tap_pu
    phase_control.specified_value = (
        phase_flow.active_power_from_pu * ac_result.settings.base_power_mva
    )
    assert not update_control_overrides(system, ac_result, overrides)
    assert shunt_injections_by_bus(system, overrides)[buses[3].number] == pytest.approx(
        20.0
    )
    (shunt_result,) = shunt_results(system, ac_result, overrides)
    assert shunt_result.reactive_injection_mvar == pytest.approx(20.0)


def test_unavailable_control_devices_are_ignored_and_shunts_need_active_banks() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    unavailable_ltc = LTCTransformer(
        name="Unavailable LTC",
        available=False,
        from_bus=buses[3],
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        min_tap_pu=0.9,
        max_tap_pu=1.1,
        controlled_bus=buses[4],
    )
    empty_shunt = SwitchedShunt(
        name="Empty switched shunt",
        from_bus=buses[3],
        control_mode="D",
        min_voltage=2.0,
    )
    system.add_components(unavailable_ltc, empty_shunt)
    overrides = build_control_overrides(system)
    result = NewtonRaphsonACPF().solve(system)

    assert unavailable_ltc.uuid not in overrides.transformer_taps
    assert not update_control_overrides(system, result, overrides)


def test_ltc_control_requires_controlled_bus_voltage_limits() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    buses[4].min_voltage_pu = None
    ltc = LTCTransformer(
        name="LTC without voltage limits",
        from_bus=buses[3],
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        min_tap_pu=0.9,
        max_tap_pu=1.1,
        controlled_bus=buses[4],
    )
    system.add_components(ltc)
    overrides = build_control_overrides(system)
    result = NewtonRaphsonACPF().solve(system)

    with pytest.raises(PowerFlowError, match="has no voltage limits"):
        update_control_overrides(system, result, overrides)


def test_switched_shunt_steps_down_when_controlled_voltage_is_high() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    bank = BusShuntBank(
        name="Negative shunt bank",
        bank_number=1,
        reactive_power_per_unit=-10.0,
        total_units=2,
    )
    shunt = SwitchedShunt(
        name="High voltage shunt",
        from_bus=buses[3],
        control_mode="D",
        min_voltage=0.4,
        max_voltage=0.5,
        banks=[bank],
    )
    system.add_components(bank, shunt)
    overrides = build_control_overrides(system)
    result = NewtonRaphsonACPF().solve(system)

    assert update_control_overrides(system, result, overrides)
    assert overrides.switched_shunts[shunt.uuid] == pytest.approx(-10.0)
    assert shunt_injections_by_bus(system, overrides)[buses[3].number] == pytest.approx(
        -10.0
    )


def test_control_updates_skip_inactive_devices_and_clamp_high_voltage_taps() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    controlled_bus = buses[3]
    controlled_bus.min_voltage_pu = 0.4
    controlled_bus.max_voltage_pu = 0.5
    ltc = LTCTransformer(
        name="High voltage LTC",
        from_bus=controlled_bus,
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        min_tap_pu=0.9,
        max_tap_pu=1.1,
        number_of_taps=10,
        controlled_bus=controlled_bus,
    )
    phase_transformer = PhaseShiftingTransformer(
        name="Controlled phase shifter",
        from_bus=buses[3],
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        phase_shift_degrees=0.0,
    )
    in_range_bus = buses[4]
    in_range_bus.min_voltage_pu = 0.4
    in_range_bus.max_voltage_pu = 2.0
    in_range_ltc = LTCTransformer(
        name="In-range LTC",
        from_bus=in_range_bus,
        to_bus=buses[5],
        resistance_pu=0.01,
        reactance_pu=0.1,
        min_tap_pu=0.9,
        max_tap_pu=1.1,
        controlled_bus=in_range_bus,
    )
    zero_reactance_transformer = PhaseShiftingTransformer(
        name="Zero-reactance phase shifter",
        from_bus=buses[4],
        to_bus=buses[5],
        resistance_pu=0.01,
        reactance_pu=0.1,
        phase_shift_degrees=0.0,
    )
    controls = (
        TransformerControl(
            name="Unattached phase control",
            from_bus=buses[3],
            to_bus=buses[4],
            phase_control_type="P",
            specified_value=1.0,
        ),
        TransformerControl(
            name="Zero phase correction",
            from_bus=buses[3],
            to_bus=buses[4],
            transformer=phase_transformer,
            phase_control_type="P",
            specified_value=0.0,
        ),
        TransformerControl(
            name="Non-actionable phase control",
            from_bus=buses[3],
            to_bus=buses[4],
            transformer=phase_transformer,
            phase_control_type="V",
            specified_value=1.0,
        ),
        TransformerControl(
            name="Zero-reactance phase control",
            from_bus=buses[4],
            to_bus=buses[5],
            transformer=zero_reactance_transformer,
            phase_control_type="P",
            specified_value=1.0,
        ),
    )
    inactive_shunt = SwitchedShunt(
        name="Inactive shunt",
        from_bus=buses[3],
        control_mode="F",
        min_voltage=0.0,
        max_voltage=2.0,
    )
    in_range_shunt = SwitchedShunt(
        name="In-range shunt",
        from_bus=buses[3],
        control_mode="D",
        min_voltage=0.4,
        max_voltage=2.0,
    )
    system.add_components(
        ltc,
        in_range_ltc,
        phase_transformer,
        zero_reactance_transformer,
        *controls,
        inactive_shunt,
        in_range_shunt,
    )
    overrides = build_control_overrides(system)
    result = NewtonRaphsonACPF().solve(system)
    phase_flow = next(
        item for item in result.transformers if item.name == phase_transformer.name
    )
    controls[1].specified_value = (
        phase_flow.active_power_from_pu * result.settings.base_power_mva
    )
    phase_transformer.reactance_pu = 1e10
    zero_reactance_transformer.reactance_pu = 0.0

    assert update_control_overrides(system, result, overrides)
    assert overrides.transformer_taps[ltc.uuid] == pytest.approx(0.98)
    assert overrides.transformer_taps[in_range_ltc.uuid] == pytest.approx(1.0)
    assert overrides.phase_shifts[phase_transformer.uuid] == 0.0


def _tap_regulated_link(min_tap: float, max_tap: float):
    system, line = _lcc_case()
    for control in (line.rectifier_control, line.inverter_control):
        control.min_transformer_tap = min_tap
        control.max_transformer_tap = max_tap
    (link,) = build_lcc_links(system)
    return system, link


def test_tap_regulating_converter_holds_angle_and_moves_tap() -> None:
    _, link = _tap_regulated_link(0.8, 1.3)

    assert link.rectifier.regulates_tap and link.inverter.regulates_tap
    state, result = solve_link(link, {3: 1.0, 4: 1.0}, 100.0)

    assert result.rectifier_angle_degrees == pytest.approx(15.0)
    assert result.inverter_angle_degrees == pytest.approx(15.0)
    assert 0.8 < state.rectifier_tap_pu < 1.3
    assert result.rectifier_power_mw == pytest.approx(20.0, rel=1e-5)
    assert result.inverter_voltage_kv == pytest.approx(600.0, rel=1e-5)
    links, changed = enforce_link_limits((link,), {3: 1.0, 4: 1.0}, 100.0)
    assert not changed and links == (link,)


def test_saturated_converter_tap_switches_to_angle_regulation() -> None:
    _, link = _tap_regulated_link(1.02, 1.3)

    switched, state, result = solve_link_with_limits(link, {3: 1.0, 4: 1.0}, 100.0)

    assert not switched.inverter.regulates_tap
    assert switched.inverter.tap_pu == pytest.approx(1.02)
    assert result.inverter_angle_degrees < 15.0
    assert result.inverter_voltage_kv == pytest.approx(600.0, rel=1e-5)
    assert state.inverter_tap_pu == pytest.approx(1.02)
    _, changed = enforce_link_limits((link,), {3: 1.0, 4: 1.0}, 100.0)
    assert changed


def test_unified_link_states_respect_regulator_kinds() -> None:
    _, tap_link = _tap_regulated_link(0.8, 1.3)
    system, _ = _lcc_case()
    (angle_link,) = build_lcc_links(system)

    assert valid_link_variables(tap_link, np.array([1.0, 1.1, 0.9]))
    assert not valid_link_variables(tap_link, np.array([1.0, -1.0, 0.9]))
    assert not valid_link_variables(tap_link, np.array([-1.0, 1.1, 0.9]))
    assert not valid_link_variables(tap_link, np.array([1.0, 1.1]))
    assert valid_link_variables(angle_link, np.array([1.0, 15.0, 15.0]))
    assert not valid_link_variables(angle_link, np.array([1.0, 95.0, 15.0]))
    assert initial_link_variables(tap_link)[1:] == (1.0, 1.0)


def test_seeded_link_variables_fall_back_when_the_link_cannot_be_solved() -> None:
    system, _ = _lcc_case()
    (link,) = build_lcc_links(system)

    assert seeded_link_variables(link, {3: 1.0}, 100.0) == initial_link_variables(link)
    seeded = seeded_link_variables(link, {3: 1.0, 4: 1.0}, 100.0)
    assert seeded == pytest.approx(_solved_link_variables(link))


def _solved_link_variables(link) -> tuple[float, float, float]:
    state, _ = solve_link(link, {3: 1.0, 4: 1.0}, 100.0)
    return state.current_ka, state.rectifier_angle_degrees, state.inverter_angle_degrees


def test_initial_current_without_power_or_current_setpoint_uses_rating() -> None:
    system, _ = _lcc_case(
        rectifier_control_type="V",
        rectifier_setpoint=600.0,
        inverter_control_type="F",
        inverter_setpoint=None,
    )
    (link,) = build_lcc_links(system)

    assert initial_link_variables(link)[0] == pytest.approx(0.8)


def test_reactive_factor_without_overlap_reduces_to_tan_angle() -> None:
    assert _reactive_factor(15.0, 0.0) == pytest.approx(math.tan(math.radians(15.0)))
    assert _reactive_factor(15.0, 20.0) > math.tan(math.radians(15.0))


def test_sequential_streams_one_outer_iteration_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system, _ = _lcc_case()

    result = NewtonRaphsonACPF(approach="sequential", print_iterations=True).solve(
        system
    )

    output = capsys.readouterr().out
    assert output.count("NewtonRaphsonACPF iterations") == 1
    rows = [line for line in output.splitlines() if line.startswith("|   ")]
    assert len(rows) == result.iteration_count + 1
    assert "Maximum |dP| mismatch" in output
    assert result.settings is result.ac_result.settings
    assert result.buses == result.ac_result.buses
    assert result.generators == result.ac_result.generators
    assert result.lines == result.ac_result.lines
    assert result.transformers == result.ac_result.transformers


def test_ltc_controlled_side_and_reversal_lock() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    ltc = next(
        item
        for item in system.get_components(LTCTransformer)
        if item.from_bus.number == 1
    )
    adjacency = _network_adjacency(system)

    assert _controlled_side(adjacency, ltc, buses[1]) == 1.0
    assert _controlled_side(adjacency, ltc, buses[3]) == -1.0
    assert _controlled_side(adjacency, ltc, buses[5]) == -1.0
    overrides = build_control_overrides(system)
    assert _step_allowed(overrides, ltc.uuid, 1.0)
    assert _step_allowed(overrides, ltc.uuid, 1.0)
    assert not _step_allowed(overrides, ltc.uuid, -1.0)
    assert not _step_allowed(overrides, ltc.uuid, 1.0)


def _phase_shifter_case(*, measured_at_to: bool):
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    transformer = PhaseShiftingTransformer(
        name="Secant phase shifter",
        from_bus=buses[3],
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        phase_shift_degrees=0.0,
    )
    control = TransformerControl(
        name="Secant phase control",
        from_bus=buses[3],
        to_bus=buses[4],
        transformer=transformer,
        phase_control_type="P",
        measurement_bus=buses[4] if measured_at_to else None,
        min_phase_shift=-30.0,
        max_phase_shift=30.0,
    )
    system.add_components(transformer, control)
    result = NewtonRaphsonACPF().solve(system)
    flow = next(item for item in result.transformers if item.name == transformer.name)
    measured = flow.active_power_to_pu if measured_at_to else flow.active_power_from_pu
    control.specified_value = measured * result.settings.base_power_mva + 10.0
    return system, transformer, result, measured * result.settings.base_power_mva


def test_phase_shifter_uses_secant_sensitivity_from_previous_move() -> None:
    system, transformer, result, flow_mw = _phase_shifter_case(measured_at_to=False)
    overrides = build_control_overrides(system)
    overrides.phase_history[transformer.uuid] = (-1.0, flow_mw + 20.0)

    assert update_control_overrides(system, result, overrides)

    assert overrides.phase_shifts[transformer.uuid] == pytest.approx(-0.5)
    assert overrides.phase_history[transformer.uuid] == (0.0, pytest.approx(flow_mw))


def test_phase_shifter_measured_at_to_bus_moves_toward_its_setpoint() -> None:
    system, transformer, result, _ = _phase_shifter_case(measured_at_to=True)
    overrides = build_control_overrides(system)

    assert update_control_overrides(system, result, overrides)

    assert overrides.phase_shifts[transformer.uuid] > 0.0


def test_line_shunts_connect_at_extremity_only_on_in_service_circuits() -> None:
    system = load_system(_PWF_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}

    def line_shunt(name: str, circuit: str, reactive: float) -> SwitchedShunt:
        bank = LineShuntBank(
            name=f"{name}-bank", bank_number=1, reactive_power_per_unit=reactive
        )
        shunt = SwitchedShunt(
            name=name,
            from_bus=buses[3],
            to_bus=buses[5],
            circuit=circuit,
            control_mode="F",
            initial_reactive_injection=reactive,
            extremity_bus=buses[5],
            banks=[bank],
        )
        system.add_components(bank, shunt)
        return shunt

    line_shunt("reactor on circuit 1", "1", -30.0)
    line_shunt("reactor on missing circuit", "7", -40.0)
    off_bus_shunt = line_shunt("reactor at an off bus", "1", -50.0)
    off_bus_shunt.extremity_bus = buses[9]
    buses[9].available = False
    unavailable = line_shunt("unavailable reactor", "1", -60.0)
    unavailable.available = False

    injections = shunt_injections_by_bus(system, build_control_overrides(system))

    assert injections == {5: pytest.approx(-30.0)}


def test_unified_solver_reports_a_nonconverged_ac_subproblem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system, _ = _lcc_case()
    solver = UnifiedACDCNewtonRaphson()
    failed = replace(
        NewtonRaphsonACPF(max_iterations=0).solve(system),
        converged=False,
        message="inner Newton-Raphson stalled",
    )
    monkeypatch.setattr(solver._ac_solver, "solve", lambda *args, **kwargs: failed)

    result = solver.solve(system)

    assert not result.converged
    assert result.message == "inner Newton-Raphson stalled"
    assert result.ac_result is failed
