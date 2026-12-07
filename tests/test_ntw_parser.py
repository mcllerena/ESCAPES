from pathlib import Path

import pytest

from escapes import load_system
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Generator,
    Line,
    Load,
    ProgramConstant,
    Transformer2W,
)
from escapes.parsers.static.ntw import NTWParseError
from escapes.solvers import FastDecoupledNewtonRaphsonACPF, NewtonRaphsonACPF
from escapes.system import PowerFlowCase

_FIXTURE = Path(__file__).parent / "data" / "ntw" / "9bus.ntw"


def test_ntw_parser_maps_core_components_and_per_unit_bases() -> None:
    system = load_system(_FIXTURE)

    assert isinstance(system, PowerFlowCase)
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    loads = tuple(system.get_components(Load))
    generators = tuple(system.get_components(Generator))
    lines = tuple(system.get_components(Line))
    transformers = tuple(system.get_components(Transformer2W))
    base = next(system.get_components(ProgramConstant))

    assert len(buses) == 9
    assert len(loads) == 3
    assert len(generators) == 3
    assert len(lines) == 6
    assert len(transformers) == 3
    assert base.mnemonic == "BASE"
    assert base.value == 100.0
    assert buses[1].bus_type == ACBusTypes.REF
    assert buses[2].bus_type == ACBusTypes.PV
    assert buses[4].bus_type == ACBusTypes.PQ
    assert buses[1].base_voltage_kv == 16.5
    assert buses[1].voltage_pu == 0.98

    load = next(load for load in loads if load.bus.number == 5)
    assert load.active_power == 1.25
    assert load.reactive_power == 0.5
    assert load.active_power_base == 100.0

    generator = next(generator for generator in generators if generator.bus.number == 1)
    assert generator.base_power == 247.5
    assert generator.active_power == pytest.approx(1.431)
    assert generator.max_reactive_power == pytest.approx(1.304)
    assert generator.min_reactive_power == pytest.approx(-1.304)

    line = next(
        line
        for line in lines
        if line.from_bus.number == 4 and line.to_bus.number == 5
    )
    assert line.resistance_pu == 0.01
    assert line.reactance_pu == 0.085
    assert line.susceptance == pytest.approx(0.176)
    assert line.normal_capacity == 3.0

    transformer = next(
        transformer
        for transformer in transformers
        if transformer.from_bus.number == 1 and transformer.to_bus.number == 4
    )
    assert transformer.reactance_pu == pytest.approx(0.0576)
    assert transformer.tap_pu == 1.0
    assert transformer.phase_shift_degrees == 0.0


def test_ntw_case_is_compatible_with_newton_raphson() -> None:
    result = NewtonRaphsonACPF().solve(load_system(_FIXTURE))

    assert result.settings.base_power_mva == 100.0
    assert len(result.buses) == 9


def test_ntw_case_is_compatible_with_fast_decoupled_newton_raphson() -> None:
    result = FastDecoupledNewtonRaphsonACPF().solve(load_system(_FIXTURE))

    assert result.settings.base_power_mva == 100.0
    assert len(result.buses) == 9


def test_newton_raphson_omits_unavailable_ntw_branches() -> None:
    system = load_system(_FIXTURE)
    line = next(
        line
        for line in system.get_components(Line)
        if line.from_bus.number == 4 and line.to_bus.number == 5
    )
    line.available = False

    result = NewtonRaphsonACPF().solve(system)

    assert len(result.lines) == 5


def test_ntw_parser_rejects_references_to_missing_buses(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        prefix, separator, remainder = line.partition(",")
        if prefix.strip() == "5" and "125.000" in remainder:
            lines[index] = f"{prefix.replace('5', '99', 1)}{separator}{remainder}"
            break
    else:
        pytest.fail("fixture load record was not found")

    source = tmp_path / "missing-bus.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match=r"LOAD\.BUS_ID: references missing bus 99"):
        load_system(source)


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("invalid", "expected date, time, and system base MVA"),
        ("20230613 16:06:04 invalid", "invalid system base MVA"),
        ("20230613 16:06:04 0", "system base MVA must be positive"),
    ],
)
def test_ntw_parser_rejects_invalid_header_base(
    tmp_path: Path, header: str, message: str
) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    lines[1] = header
    source = tmp_path / "invalid-header.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match=message):
        load_system(source)


def test_ntw_parser_rejects_missing_header_base(tmp_path: Path) -> None:
    source = tmp_path / "missing-header.ntw"
    source.write_text("7 3\n", encoding="cp1252")

    with pytest.raises(NTWParseError, match="missing its base-power line"):
        load_system(source)


def test_ntw_parser_rejects_files_without_bus_records(tmp_path: Path) -> None:
    source = tmp_path / "empty.ntw"
    source.write_text(
        "7 3\n20230613 16:06:04 100.0\nTest network\nBEGIN BUS DATA\n",
        encoding="cp1252",
    )

    with pytest.raises(NTWParseError, match="no bus records"):
        load_system(source)


def test_ntw_parser_rejects_nonempty_unsupported_equipment_sections(
    tmp_path: Path,
) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "BEGIN OF FACTS DATA" in line:
            lines.insert(index + 1, "1, 0, 0")
            break
    else:
        pytest.fail("fixture FACTS section was not found")
    source = tmp_path / "unsupported-facts.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match="FACTS records are not supported"):
        load_system(source)


def test_ntw_parser_rejects_malformed_quoted_records(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    header_index = next(
        index for index, line in enumerate(lines) if line.startswith("(BUS_ID)")
    )
    lines.insert(header_index + 1, "1, 'unterminated bus name")
    source = tmp_path / "malformed-record.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match="could not tokenize NTW record"):
        load_system(source)


def test_ntw_parser_rejects_active_bus_shunts(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "'Bus 1" in line:
            lines[index] = line.replace(
                ",  3, 0,     0.000,     0.000,",
                ",  3, 1,     1.000,     0.000,",
                1,
            )
            break
    else:
        pytest.fail("fixture bus record was not found")
    source = tmp_path / "bus-shunt.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match="non-zero bus shunts are not supported"):
        load_system(source)


def test_ntw_parser_maps_named_areas(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "0.000,'0.000" in line:
            lines[index] = line.replace("'0.000", "'Area One", 1)
            break
    else:
        pytest.fail("fixture area record was not found")
    source = tmp_path / "named-area.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    system = load_system(source)
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 1)

    assert bus.area_name == "Area One"


def test_ntw_parser_rejects_unknown_bus_type_codes(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "'Bus 1" in line:
            lines[index] = line.replace(",  3, 0,", ",  9, 0,", 1)
            break
    else:
        pytest.fail("fixture bus record was not found")
    source = tmp_path / "unknown-bus-type.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match="unsupported bus type code 9"):
        load_system(source)
