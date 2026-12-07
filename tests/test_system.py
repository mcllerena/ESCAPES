"""Tests for the generic ESCAPES system summary."""

import pytest

from escapes.models.static import (
    ACBus,
    ConverterControl,
    ConverterStation,
    DCBus,
    DCLineData,
    PowerFlowOption,
    ProgramConstant,
    TwoTerminalLCCLine,
)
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


def test_system_info_shows_lcc_line_without_composed_components(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ac_bus = ACBus(name="ac-bus", number=1)
    rectifier_bus = DCBus(name="dc-positive", number=10, polarity="+")
    inverter_bus = DCBus(name="dc-negative", number=20, polarity="-")
    station = ConverterStation(
        name="converter-1",
        number=1,
        ac_bus=ac_bus,
        dc_bus=rectifier_bus,
        mode="R",
        bridges=4,
        current=100.0,
        commutation_reactance=10.0,
        secondary_voltage=100.0,
        transformer_power=100.0,
    )
    control = ConverterControl(
        name="converter-control-1",
        converter=station,
        converter_control_type="P",
    )
    link_data = DCLineData(name="link-1", number=1, voltage=500.0, power_base=100.0)
    line = TwoTerminalLCCLine(
        name="dc-line-1",
        from_bus=rectifier_bus,
        to_bus=inverter_bus,
        resistance=1.0,
        line_data=link_data,
        rectifier=station,
        rectifier_control=control,
    )
    system = PowerFlowCase(name="lcc-case")
    system.add_components(
        ac_bus, rectifier_bus, inverter_bus, station, control, link_data, line
    )

    system.info()
    _, _, component_table = capsys.readouterr().out.partition("Component Information")

    assert "TwoTerminalLCCLine" in component_table
    assert "DCLineData" not in component_table
    assert "ConverterStation" not in component_table
    assert "ConverterControl" not in component_table
    assert len(list(system.get_components(DCLineData))) == 1
    assert len(list(system.get_components(ConverterStation))) == 1
    assert len(list(system.get_components(ConverterControl))) == 1
