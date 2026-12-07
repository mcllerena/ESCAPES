"""Tests for the fast-decoupled AC Newton-Raphson solver."""

from pathlib import Path

import pytest

from escapes.models.static import ACBus, ACBusTypes
from escapes.parsers.static.pwf import parse_pwf
from escapes.solvers import (
    FastDecoupledNewtonRaphsonACPF,
    NewtonRaphsonACPF,
    PowerFlowConvergenceError,
    PowerFlowError,
)

_FIXTURES = Path(__file__).parent / "data" / "pwf"


@pytest.mark.parametrize(
    "filename",
    ("d_9nodes.pwf", "d_33nodes_facts.pwf", "d_107nodes.pwf"),
)
def test_fast_decoupled_converges_pwf_cases(filename: str) -> None:
    system = parse_pwf(_FIXTURES / filename)

    result = FastDecoupledNewtonRaphsonACPF().solve(system)
    reference = NewtonRaphsonACPF().solve(system)

    assert result.iteration_count == result.iterations[-1].iteration
    assert result.p_angle_iterations == result.q_voltage_iterations
    assert result.p_angle_iterations == result.iteration_count
    assert result.iterations[-1].max_active_mismatch_pu <= (
        result.settings.active_tolerance_mw / result.settings.base_power_mva
    )
    assert result.iterations[-1].max_reactive_mismatch_pu <= (
        result.settings.reactive_tolerance_mvar / result.settings.base_power_mva
    )
    assert len(result.buses) == len(reference.buses)
    for bus in result.buses:
        reference_bus = reference.buses_by_number[bus.number]
        assert bus.voltage_magnitude_pu == pytest.approx(
            reference_bus.voltage_magnitude_pu, abs=0.01
        )
        assert bus.voltage_angle_degrees == pytest.approx(
            reference_bus.voltage_angle_degrees, abs=0.2
        )
    assert result.lines
    assert result.transformers


def test_fast_decoupled_uses_shared_pwf_options_and_prints_iterations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system = parse_pwf(_FIXTURES / "d_33nodes_facts.pwf")

    result = FastDecoupledNewtonRaphsonACPF(print_iterations=True).solve(system)
    output = capsys.readouterr().out
    reference = NewtonRaphsonACPF().solve(system)

    assert result.settings == reference.settings
    assert "FastDecoupledNewtonRaphsonACPF iterations" in output
    assert "max |dP| MW" in output
    assert "Maximum |dP| mismatch:" in output
    assert "Maximum |dQ| mismatch:" in output
    assert "bus " in output
    assert result.iterations[-1].max_p_over_v_before_update_pu >= 0
    assert result.iterations[-1].max_q_over_v_before_update_pu >= 0


def test_fast_decoupled_raises_when_iteration_limit_is_exhausted() -> None:
    system = parse_pwf(_FIXTURES / "d_9nodes.pwf")

    with pytest.raises(PowerFlowConvergenceError, match="Fast-decoupled"):
        FastDecoupledNewtonRaphsonACPF(max_iterations=0).solve(system)


def test_fast_decoupled_rejects_isolated_bus_type() -> None:
    system = parse_pwf(_FIXTURES / "d_9nodes.pwf")
    next(system.get_components(ACBus)).bus_type = ACBusTypes.ISOLATED

    with pytest.raises(PowerFlowError, match="isolated buses are not supported"):
        FastDecoupledNewtonRaphsonACPF().solve(system)


def test_fast_decoupled_accepts_slack_bus_type() -> None:
    system = parse_pwf(_FIXTURES / "d_9nodes.pwf")
    reference_bus = next(
        bus for bus in system.get_components(ACBus) if bus.bus_type == ACBusTypes.REF
    )
    reference_bus.bus_type = ACBusTypes.SLACK

    result = FastDecoupledNewtonRaphsonACPF().solve(system)

    assert result.buses_by_number[reference_bus.number].bus_type is ACBusTypes.SLACK
