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
    Generator,
    Line,
    OptionState,
    PowerFlowOption,
    Transformer2W,
)
from escapes.printing import (
    get_bus_results,
    get_gen_results,
    get_line_results,
    get_transformer_results,
)
from escapes.solvers import (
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
    result = NewtonRaphsonACPF().solve(load_system(_FIXTURES / "d_107nodes.pwf"))

    assert result.q_limit_events
    assert result.buses_by_number[301].bus_type == ACBusTypes.PQ


def test_newton_raphson_raises_on_non_convergence() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    with pytest.raises(PowerFlowConvergenceError, match="did not converge"):
        NewtonRaphsonACPF(max_iterations=0).solve(system)


def test_newton_raphson_rejects_buses_disconnected_from_reference() -> None:
    system = PowerFlowCase(name="disconnected")
    system.add_components(
        ACBus(name="reference", number=1, bus_type=ACBusTypes.SLACK),
        ACBus(name="isolated", number=2, bus_type=ACBusTypes.PQ),
    )

    with pytest.raises(PowerFlowError, match="disconnected from the reference"):
        NewtonRaphsonACPF().solve(system)


def test_newton_raphson_rejects_isolated_bus_type() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    next(system.get_components(ACBus)).bus_type = ACBusTypes.ISOLATED

    with pytest.raises(PowerFlowError, match="isolated buses are not supported"):
        NewtonRaphsonACPF().solve(system)
