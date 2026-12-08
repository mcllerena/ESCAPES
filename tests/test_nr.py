"""Tests for the full AC Newton-Raphson power-flow solver."""

from pathlib import Path

import pytest

from escapes import load_system
from escapes.constants import (
    DEFAULT_NR_MAX_ITERATIONS,
    DEFAULT_NR_TOLERANCE_PU,
    DEFAULT_POWER_BASE_MVA,
)
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    ConverterControl,
    ConverterStation,
    DCBus,
    DCLineData,
    Generator,
    Line,
    Load,
    OptionState,
    PowerFlowOption,
    ProgramConstant,
    Transformer2W,
    TwoTerminalLCCLine,
)
from escapes.printing import (
    get_bus_results,
    get_gen_results,
    get_line_results,
    get_transformer_results,
)
from escapes.solvers import (
    ACDCPowerFlowResult,
    NewtonRaphsonACPF,
    PowerFlowConvergenceError,
    PowerFlowError,
)
from escapes.system import PowerFlowCase

_FIXTURES = Path(__file__).parent / "data" / "pwf"
_CASE_NAMES = (
    "d_9nodes.pwf",
    "d_33nodes.pwf",
    "d_33nodes_facts.pwf",
    "d_65nodes.pwf",
    "d_107nodes.pwf",
)


@pytest.mark.parametrize("filename", _CASE_NAMES)
def test_newton_raphson_converges_pwf_cases(filename: str) -> None:
    system = load_system(_FIXTURES / filename)
    original_bus_states = {
        bus.number: (bus.voltage_pu, bus.angle_degrees)
        for bus in system.get_components(ACBus)
    }

    result = NewtonRaphsonACPF().solve(system)

    assert len(result.buses) == len(original_bus_states)
    assert result.iteration_count <= result.settings.max_iterations
    assert result.buses_by_number.keys() == original_bus_states.keys()
    assert result.settings.base_power_mva > 0
    assert all(
        (bus.voltage_pu, bus.angle_degrees) == original_bus_states[bus.number]
        for bus in system.get_components(ACBus)
    )
    final_iteration = result.iterations[-1]
    assert (
        final_iteration.max_active_mismatch_pu
        <= result.settings.active_tolerance_mw / result.settings.base_power_mva
    )
    assert (
        final_iteration.max_reactive_mismatch_pu
        <= result.settings.reactive_tolerance_mvar / result.settings.base_power_mva
    )


def test_bus_results_are_sorted_and_use_physical_power_units() -> None:
    result = NewtonRaphsonACPF().solve(load_system(_FIXTURES / "d_9nodes.pwf"))

    frame = get_bus_results(
        result.buses,
        base_power_mva=result.settings.base_power_mva,
    )

    assert tuple(frame.columns) == (
        "Bus",
        "Name",
        "Type",
        "V (p.u.)",
        "Angle (deg)",
        "P inj (MW)",
        "Q inj (MVAr)",
    )
    assert frame["Bus"].tolist() == sorted(frame["Bus"].tolist())
    assert frame.loc[0, "Type"] == "Slack"
    assert frame.loc[0, "P inj (MW)"] == pytest.approx(
        result.buses[0].active_power_injection_pu * result.settings.base_power_mva
    )


def test_generator_results_only_resolve_unique_bus_outputs() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    generator = next(iter(system.get_components(Generator)))
    system.add_components(
        Generator(name="Additional generator", bus=generator.bus, active_power=0.0)
    )
    result = NewtonRaphsonACPF().solve(system)

    frame = get_gen_results(
        result.generators,
        base_power_mva=result.settings.base_power_mva,
    )
    shared_bus = frame[frame["Bus"] == generator.bus.number]

    assert len(shared_bus) == 2
    assert not shared_bus["Output resolved"].any()
    assert shared_bus["P output (MW)"].isna().all()
    assert shared_bus["Q output (MVAr)"].isna().all()


def test_line_and_transformer_results_include_terminal_flows() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    result = NewtonRaphsonACPF().solve(system)

    line_results = get_line_results(
        result.lines,
        base_power_mva=result.settings.base_power_mva,
    )
    transformer_results = get_transformer_results(
        result.transformers,
        base_power_mva=result.settings.base_power_mva,
    )

    assert len(line_results) == len(tuple(system.get_components(Line)))
    assert len(transformer_results) == len(tuple(system.get_components(Transformer2W)))
    assert not line_results.empty
    assert not transformer_results.empty
    assert "P loss (MW)" in line_results
    assert "Tap (p.u.)" in transformer_results
    assert "Phase shift (deg)" in transformer_results


def test_newton_raphson_uses_pwf_options_and_constants() -> None:
    system = load_system(_FIXTURES / "d_33nodes_facts.pwf")

    settings = NewtonRaphsonACPF().solve(system).settings

    assert settings.base_power_mva == pytest.approx(100.0)
    assert settings.max_iterations == 90
    assert settings.active_tolerance_mw == pytest.approx(1.0)
    assert settings.reactive_tolerance_mvar == pytest.approx(1.0)
    assert settings.q_limit_tolerance_mvar == pytest.approx(4.0)
    assert settings.enforce_q_limits
    assert not settings.flat_start
    assert settings.step_limits
    assert settings.max_angle_step_rad == pytest.approx(0.05)
    assert settings.max_voltage_step_pu == pytest.approx(0.05)


def test_tolerance_override_and_iteration_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    result = NewtonRaphsonACPF(
        max_iterations=7,
        tolerance=1e-4,
        active_tolerance_mw=0.25,
        print_iterations=True,
    ).solve(system)
    output = capsys.readouterr().out

    assert result.settings.max_iterations == 7
    assert result.settings.active_tolerance_mw == pytest.approx(0.25)
    assert result.settings.reactive_tolerance_mvar == pytest.approx(0.01)
    assert "NewtonRaphsonACPF iterations" in output
    assert "Iteration history" not in output
    assert "+===" in output
    assert "|" in output
    assert "max |dP| MW" in output
    assert "max |dQ| MVAr" in output
    assert "||r||inf p.u." in output
    assert "max |dtheta| deg" in output
    assert str(result.iteration_count) in output
    assert "Maximum |dP| mismatch:" in output
    assert "Maximum |dQ| mismatch:" in output
    assert "MW" in output
    assert "MVAr" in output


def test_newton_raphson_honors_flat_start_option() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    system.add_components(
        PowerFlowOption(
            name="FLAT-TEST",
            option="FLAT",
            state=OptionState.ACTIVATED,
        )
    )

    result = NewtonRaphsonACPF().solve(system)

    assert result.settings.flat_start
    assert result.iteration_count > 0
    assert result.buses_by_number[3].voltage_magnitude_pu == pytest.approx(
        0.9887, abs=1e-3
    )


def test_newton_raphson_uses_constants_defaults_when_absent() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    settings = NewtonRaphsonACPF().solve(system).settings

    assert settings.base_power_mva == DEFAULT_POWER_BASE_MVA
    assert settings.max_iterations == DEFAULT_NR_MAX_ITERATIONS
    assert settings.active_tolerance_mw == pytest.approx(
        DEFAULT_NR_TOLERANCE_PU * DEFAULT_POWER_BASE_MVA
    )
    assert settings.reactive_tolerance_mvar == pytest.approx(
        DEFAULT_NR_TOLERANCE_PU * DEFAULT_POWER_BASE_MVA
    )
    assert settings.q_limit_tolerance_mvar == 0.0
    assert settings.enforce_q_limits
    assert not settings.step_limits


def test_newton_raphson_enforces_reactive_generation_limits() -> None:
    system = load_system(_FIXTURES / "d_107nodes.pwf")
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 301)
    system.add_components(
        Load(
            name="Reactive-limit test load",
            bus=bus,
            reactive_power=5.0,
            reactive_power_base=100.0,
        )
    )

    result = NewtonRaphsonACPF().solve(system)

    assert result.q_limit_events
    assert result.buses_by_number[301].bus_type == ACBusTypes.PQ


def test_newton_raphson_raises_on_non_convergence() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    with pytest.raises(PowerFlowConvergenceError, match="did not converge"):
        NewtonRaphsonACPF(max_iterations=0).solve(system)


def test_newton_raphson_assigns_reference_to_unreferenced_island() -> None:
    system = PowerFlowCase(name="disconnected")
    system.add_components(
        ACBus(name="reference", number=1, bus_type=ACBusTypes.SLACK),
        ACBus(name="isolated", number=2, bus_type=ACBusTypes.PQ),
    )

    result = NewtonRaphsonACPF().solve(system)

    assert result.buses_by_number[2].bus_type == ACBusTypes.SLACK


def test_sequential_approach_solves_ac_only_case() -> None:
    result = NewtonRaphsonACPF(approach="sequential").solve(
        load_system(_FIXTURES / "d_9nodes.pwf")
    )

    assert isinstance(result, ACDCPowerFlowResult)
    assert result.method == "sequential"
    assert result.lcc_results == ()
    assert result.ac_result.iteration_count > 0


def test_unified_approach_solves_ac_and_lcc_equations_together() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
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
        converter_control_type="P",
        specified_value=20.0,
        converter_angle=15.0,
        min_converter_angle=0.0,
        max_converter_angle=90.0,
    )
    inverter_control = ConverterControl(
        name="Test inverter control",
        converter=inverter,
        converter_control_type="V",
        specified_value=600.0,
        converter_angle=15.0,
        min_converter_angle=0.0,
        max_converter_angle=90.0,
    )
    system.add_components(
        rectifier,
        inverter,
        rectifier_control,
        inverter_control,
    )
    system.add_components(
        TwoTerminalLCCLine(
            name="Test LCC link",
            from_bus=rectifier_dc_bus,
            to_bus=inverter_dc_bus,
            resistance=1.0,
            line_data=dc_line_data,
            rectifier=rectifier,
            inverter=inverter,
            rectifier_control=rectifier_control,
            inverter_control=inverter_control,
        )
    )

    result = NewtonRaphsonACPF(approach="unified").solve(system)

    assert isinstance(result, ACDCPowerFlowResult)
    assert result.method == "unified"
    assert len(result.lcc_results) == 1
    assert result.lcc_results[0].rectifier_power_mw == pytest.approx(20.0)
    assert result.ac_result.iterations[-1].max_active_mismatch_pu <= (
        result.ac_result.settings.active_tolerance_mw
        / result.ac_result.settings.base_power_mva
    )


def test_newton_raphson_reports_unconnected_isolated_buses_without_solving_them() -> (
    None
):
    system = PowerFlowCase(name="isolated-bus")
    system.add_components(
        ACBus(name="reference", number=1, bus_type=ACBusTypes.SLACK),
        ACBus(
            name="isolated",
            number=2,
            bus_type=ACBusTypes.ISOLATED,
            voltage_pu=0.98,
        ),
    )

    result = NewtonRaphsonACPF().solve(system)

    isolated = result.buses_by_number[2]
    assert isolated.bus_type == ACBusTypes.ISOLATED
    assert isolated.voltage_magnitude_pu == pytest.approx(0.98)
    assert not isolated.collapsed


def test_newton_raphson_prefers_pv_with_greatest_generation_as_island_reference() -> (
    None
):
    system = PowerFlowCase(name="unreferenced-pv-island")
    reference = ACBus(name="reference", number=1, bus_type=ACBusTypes.SLACK)
    lower_generation = ACBus(name="lower-generation", number=2, bus_type=ACBusTypes.PV)
    higher_generation = ACBus(
        name="higher-generation", number=3, bus_type=ACBusTypes.PV
    )
    system.add_components(reference, lower_generation, higher_generation)
    system.add_components(
        Generator(name="lower output", bus=lower_generation, active_power=0.1),
        Generator(name="higher output", bus=higher_generation, active_power=0.2),
        Line(
            name="island branch",
            from_bus=lower_generation,
            to_bus=higher_generation,
            resistance_pu=0.01,
            reactance_pu=0.1,
        ),
    )

    result = NewtonRaphsonACPF().solve(system)

    assert result.buses_by_number[2].bus_type == ACBusTypes.PV
    assert result.buses_by_number[3].bus_type == ACBusTypes.SLACK


def test_newton_raphson_contracts_zero_impedance_lines() -> None:
    system = PowerFlowCase(name="zero-impedance-line")
    reference = ACBus(name="reference", number=1, bus_type=ACBusTypes.SLACK)
    contracted = ACBus(name="contracted", number=2, bus_type=ACBusTypes.PQ)
    terminal = ACBus(name="terminal", number=3, bus_type=ACBusTypes.PQ)
    system.add_components(reference, contracted, terminal)
    system.add_components(
        Line(
            name="zero-impedance",
            from_bus=reference,
            to_bus=contracted,
            resistance_pu=0.0,
            reactance_pu=0.0,
        ),
        Line(
            name="regular",
            from_bus=contracted,
            to_bus=terminal,
            resistance_pu=0.01,
            reactance_pu=0.1,
        ),
    )

    result = NewtonRaphsonACPF().solve(system)

    assert len(result.buses) == 3
    assert result.buses_by_number[1].voltage_magnitude_pu == pytest.approx(
        result.buses_by_number[2].voltage_magnitude_pu
    )
    assert result.buses_by_number[2].collapsed
    assert result.buses_by_number[2].representative_bus == 1
    assert [line.name for line in result.lines] == ["regular"]


def test_newton_raphson_rejects_isolated_bus_type() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    next(system.get_components(ACBus)).bus_type = ACBusTypes.ISOLATED

    with pytest.raises(PowerFlowError, match="isolated buses are not supported"):
        NewtonRaphsonACPF().solve(system)


@pytest.mark.parametrize(
    "options",
    [
        {"max_iterations": -1},
        {"max_iterations": True},
        {"tolerance": 0.0},
        {"active_tolerance_mw": float("inf")},
        {"reactive_tolerance_mvar": -1.0},
        {"print_iterations": 1},
        {"warm_start": 1},
        {"approach": "invalid"},
    ],
)
def test_newton_raphson_rejects_invalid_constructor_options(
    options: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        NewtonRaphsonACPF(**options)


def test_newton_raphson_rejects_empty_and_duplicate_bus_sets() -> None:
    with pytest.raises(PowerFlowError, match="no AC buses"):
        NewtonRaphsonACPF().solve(PowerFlowCase(name="empty"))

    duplicate_buses = PowerFlowCase(name="duplicate buses")
    duplicate_buses.add_components(
        ACBus(name="first", number=1, bus_type=ACBusTypes.SLACK),
        ACBus(name="second", number=1, bus_type=ACBusTypes.PQ),
    )
    with pytest.raises(PowerFlowError, match="duplicate AC bus numbers"):
        NewtonRaphsonACPF().solve(duplicate_buses)


@pytest.mark.parametrize(
    ("mnemonic", "value", "message"),
    [
        ("BASE", 0.0, "DCTE.BASE"),
        ("ACIT", 2.5, "DCTE.ACIT must be an integer"),
        ("TEPA", 0.0, "active tolerance"),
        ("QLST", -1.0, "DCTE.QLST"),
    ],
)
def test_newton_raphson_rejects_invalid_program_constants(
    mnemonic: str, value: float, message: str
) -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    system.add_components(
        ProgramConstant(name=f"Invalid {mnemonic}", mnemonic=mnemonic, value=value)
    )

    with pytest.raises((PowerFlowError, ValueError), match=message):
        NewtonRaphsonACPF().solve(system)


@pytest.mark.parametrize(
    ("injections", "message"),
    [
        ({9999: (1.0, 1.0)}, "references missing bus"),
        ({3: (float("inf"), 0.0)}, "is non-finite"),
    ],
)
def test_newton_raphson_rejects_invalid_additional_injections(
    injections: dict[int, tuple[float, float]], message: str
) -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    with pytest.raises(PowerFlowError, match=message):
        NewtonRaphsonACPF().solve(system, additional_power_injections=injections)


def test_newton_raphson_rejects_unknown_initial_state_and_invalid_tap() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    with pytest.raises(PowerFlowError, match="initial bus state references missing"):
        NewtonRaphsonACPF().solve(system, initial_bus_state={9999: (1.0, 0.0)})

    transformer = next(system.get_components(Transformer2W))
    transformer.tap_pu = 0.0
    with pytest.raises(PowerFlowError, match="invalid transformer tap"):
        NewtonRaphsonACPF().solve(system)
