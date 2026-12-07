"""Tests for the generic ESCAPES system summary."""

import pytest

from escapes.models.static import ACBus, PowerFlowOption, ProgramConstant
from escapes.system import PowerFlowCase


def test_system_info_uses_generic_component_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system = PowerFlowCase(name="test")
    system.add_components(ACBus(name="bus-1", number=1))

    system.info()
    output = capsys.readouterr().out

    assert "Components attached" in output
    assert "ACBus" in output
    assert "Power Flow Information" not in output


def test_system_info_moves_pwf_configuration_counts_to_system_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system = PowerFlowCase(name="test")
    system.add_components(
        ACBus(name="bus-1", number=1),
        PowerFlowOption(name="QLIM-1", option="QLIM"),
        ProgramConstant(name="BASE-1", mnemonic="BASE", value=100.0),
    )

    system.info()
    output = capsys.readouterr().out
    system_table, _, component_table = output.partition("Component Information")

    assert "Components attached" in system_table
    assert "PowerFlowOption" in system_table
    assert "ProgramConstant" in system_table
    for component_type in ("PowerFlowOption", "ProgramConstant"):
        row = next(line for line in system_table.splitlines() if component_type in line)
        assert "1" in row
    assert "PowerFlowOption" not in component_table
    assert "ProgramConstant" not in component_table
    assert "ACBus" in component_table
    assert len(list(system.get_components(PowerFlowOption))) == 1
    assert len(list(system.get_components(ProgramConstant))) == 1
