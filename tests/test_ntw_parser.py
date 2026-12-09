from pathlib import Path

import pytest

from escapes import load_system
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Area,
    AreaInterchange,
    BusShuntBank,
    FACTSDevices,
    Generator,
    GeographicInfo,
    Line,
    LineMutualImpedance,
    Load,
    LTCTransformer,
    ProgramConstant,
    SeriesCapacitor,
    SwitchedShunt,
    Transformer2W,
    TwoTerminalLCCLine,
)
from escapes.parsers.static._branch_utils import (
    exceeds_ltc_voltage_difference_threshold,
)
from escapes.parsers.static.ntw import NTWParseError
from escapes.solvers import FastDecoupledNewtonRaphsonACPF, NewtonRaphsonACPF
from escapes.system import PowerFlowCase

_FIXTURE = Path(__file__).parent / "data" / "ntw" / "9bus.ntw"
_LARGE_FIXTURE = Path(__file__).parent / "data" / "ntw" / "case01_flow.ntw"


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
    assert len(tuple(system.get_components(LTCTransformer))) == 3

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
        line for line in lines if line.from_bus.number == 4 and line.to_bus.number == 5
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


def test_ntw_case_is_compatible_with_newton_raphson() -> None:
    result = NewtonRaphsonACPF().solve(load_system(_FIXTURE))

    assert result.settings.base_power_mva == 100.0
    assert len(result.buses) == 9


def test_ntw_case_is_compatible_with_fast_decoupled_newton_raphson() -> None:
    result = FastDecoupledNewtonRaphsonACPF().solve(load_system(_FIXTURE))

    assert result.settings.base_power_mva == 100.0
    assert len(result.buses) == 9


def test_ntw_parser_maps_facts_records_to_ntw_specific_devices(
    tmp_path: Path,
) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    facts_values = (
        "NTW-FACTS-1",
        "1",
        "2",
        "1",
        "10",
        "5.0",
        "2.0",
        "1.02",
        "10.0",
        "20.0",
        "0.9",
        "1.1",
        "1.05",
        "0.95",
        "30.0",
        "40.0",
        "10.0",
        "0.025",
        "0.18",
        "1.0",
        "0.69",
        "0.0",
        "0.57",
        "0.0",
        "1",
        "2",
    )
    lines.extend(
        (
            "BEGIN OF FACTS DATA",
            " ".join(facts_values),
            "0 / END OF FACTS DATA",
        )
    )
    source = tmp_path / "facts.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    system = load_system(source)
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    devices = tuple(system.get_components(FACTSDevices))

    assert len(devices) == 1
    device = devices[0]
    assert device.name == "NTW-FACTS-1"
    assert device.send_bus is buses[1]
    assert device.terminal_bus is buses[2]
    assert device.crc == 1
    assert device.device_type == 10
    assert device.pref_mw == 5.0
    assert device.qref_mvar == 2.0
    assert device.vset_pu == 1.02
    assert device.status == 1
    assert device.owner == 2
    assert device.ext["section"] == "FACTS"


def test_ntw_parser_maps_series_capacitors_dc_links_and_mutual_impedance(
    tmp_path: Path,
) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    lines.extend(
        (
            "BEGIN SERIES CAPACITOR DATA",
            "4, 5, '01', 0.0000, -0.0073, 300.0, 400.0, 500.0, "
            "0, 0, 0, 0, 0, 0, 1, 1, 2, '4-5#01' /",
            "0 / END OF SERIES CAPACITOR DATA",
            "BEGIN DCLINK DATA",
            "01, 1, 2, 3, 10.4700, 1250.00, 600.00, 585.00, 0.1000, 1, "
            "600.00, 1566.00, 'pole01' /",
            "1, 2, 15.00, 5.00, 0.0000, 6.1339, 500.0, 0.25480, 1.03890, "
            "1.25000, 0.92500, 0.00626, 0.0000 /",
            "2, 2, 17.00, 17.00, 0.0000, 6.2000, 345.0, 0.35362, 1.03921, "
            "1.25000, 0.92500, 0.00626, 0.0000 /",
            "0 / END OF DCLINK DATA",
            "BEGIN LINE MUTUAL IMPEDANCE DATA",
            "4 5 01 0.00 100.00 4 6 02 10.00 90.00 0.00384 -0.02963",
            "0 / END OF LINE MUTUAL IMPEDANCE DATA",
        )
    )
    source = tmp_path / "ntw-equipment.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    system = load_system(source)
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    capacitor = next(system.get_components(SeriesCapacitor))
    line = next(system.get_components(TwoTerminalLCCLine))
    mutual_impedance = next(system.get_components(LineMutualImpedance))

    assert capacitor.from_bus is buses[4]
    assert capacitor.to_bus is buses[5]
    assert capacitor.circuit == "01"
    assert capacitor.reactance_pu == -0.0073
    assert capacitor.normal_capacity == 3.0
    assert capacitor.short_term_capacity == 5.0
    assert capacitor.owner == 2
    assert line.from_bus is None
    assert line.to_bus is None
    assert line.circuit == "01"
    assert line.resistance == 10.47
    assert line.capacity == 1566.0
    assert line.ntw_dclink is not None
    assert line.ntw_dclink.rectifier.ac_bus is buses[1]
    assert line.ntw_dclink.inverter.ac_bus is buses[2]
    assert line.ntw_dclink.rectifier.min_converter_angle_degrees == 5.0
    assert line.ntw_dclink.inverter.tap_step_pu == 0.00626
    assert mutual_impedance.line_1_from_bus is buses[4]
    assert mutual_impedance.line_2_to_bus is buses[6]
    assert mutual_impedance.line_2_start_percent == 10.0
    assert mutual_impedance.mutual_reactance == -0.02963


def test_ntw_parser_maps_deenergized_bus_type_to_isolated(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "'Bus 5" in line:
            values = line.split(",")
            values[3] = "  4"
            lines[index] = ",".join(values)
            break
    else:
        pytest.fail("fixture bus record was not found")
    source = tmp_path / "isolated-bus.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    system = load_system(source)
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 5)

    assert bus.bus_type == ACBusTypes.ISOLATED


def test_ntw_parser_attaches_substation_geographic_info_to_buses(
    tmp_path: Path,
) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "'SUB 1" in line:
            lines[index] = "    1, 'Station 1', -33.0, -70.0 /"
            break
    else:
        pytest.fail("fixture substation record was not found")
    source = tmp_path / "substation-geography.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    system = load_system(source)
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 1)
    geographic_info = system.get_supplemental_attributes_with_component(
        bus, GeographicInfo
    )

    assert bus.substation_number == 1
    assert len(geographic_info) == 1
    assert geographic_info[0].geo_json.type == "Point"
    assert geographic_info[0].geo_json.coordinates == [-70.0, -33.0]
    assert system.get_num_supplemental_attributes() == 9


def test_ntw_large_case_maps_switched_shunts_and_all_supported_equipment() -> None:
    system = load_system(_LARGE_FIXTURE)
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    areas = {area.number: area for area in system.get_components(Area)}
    interchanges = tuple(system.get_components(AreaInterchange))
    switched_shunts = tuple(system.get_components(SwitchedShunt))

    assert len(buses) == 10_730
    assert len(areas) == 167
    assert len(interchanges) == 167
    assert all(bus.area_component is areas[bus.area] for bus in buses.values())
    assert all(
        interchange.area is areas[interchange.area.number]
        for interchange in interchanges
    )
    bus_shunts = [shunt for shunt in switched_shunts if shunt.to_bus is None]
    line_shunts = [shunt for shunt in switched_shunts if shunt.to_bus is not None]
    assert len(bus_shunts) == 1_064
    assert len(line_shunts) == 586
    assert sum(shunt.initial_reactive_injection for shunt in line_shunts) == (
        pytest.approx(-67_579.1)
    )
    assert all(
        shunt.extremity_bus in (shunt.from_bus, shunt.to_bus) for shunt in line_shunts
    )
    assert len(tuple(system.get_components(BusShuntBank))) == 1_310
    assert len(tuple(system.get_components(SeriesCapacitor))) == 126
    assert len(tuple(system.get_components(TwoTerminalLCCLine))) == 17
    assert len(tuple(system.get_components(LineMutualImpedance))) == 1_576
    assert system.get_num_supplemental_attributes() == 10_730

    shunt = next(shunt for shunt in switched_shunts if shunt.from_bus.number == 56)
    assert shunt.control_mode == "1"
    assert shunt.min_voltage == 0.5
    assert shunt.max_voltage == 1.3
    assert shunt.controlled_bus is buses[56]
    assert shunt.initial_reactive_injection == -180.0
    assert len(shunt.banks) == 1
    bank = shunt.banks[0]
    assert bank.state == "L"
    assert bank.total_units == 2
    assert bank.units_in_operation is None
    assert bank.reactive_power_per_unit == -180.0
    assert bank.zero_sequence_impedance_pu == -1.8
    assert (
        sum(
            bus.shunt_status
            and (bus.shunt_conductance != 0.0 or bus.shunt_susceptance != 0.0)
            for bus in buses.values()
        )
        == 5
    )


def test_ntw_parser_rejects_missing_substation_references(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "'Bus 3" in line:
            values = line.split(",")
            values[16] = " 99"
            lines[index] = ",".join(values)
            break
    else:
        pytest.fail("fixture bus record was not found")
    source = tmp_path / "missing-substation.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match="SUBSTATION references missing substation"):
        load_system(source)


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
    lines.extend(
        (
            "BEGIN OF VSC DATA",
            "1, 0, 0",
            "0 / END OF VSC DATA",
        )
    )
    source = tmp_path / "unsupported-vsc.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    with pytest.raises(NTWParseError, match="VSC records are not supported"):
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


def test_ntw_parser_maps_active_bus_shunts(tmp_path: Path) -> None:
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

    system = load_system(source)
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 1)

    assert bus.shunt_status
    assert bus.shunt_conductance == 1.0
    assert bus.shunt_susceptance == 0.0


def test_ntw_parser_maps_named_areas(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    for index, line in enumerate(lines):
        if "0.000,'0.000" in line:
            lines[index] = line.replace(
                "     0   ,     0.000,'0.000",
                "     7   ,    12.500,'Area One",
                1,
            )
            break
    else:
        pytest.fail("fixture area record was not found")
    source = tmp_path / "named-area.ntw"
    source.write_bytes("\r\n".join(lines).encode("cp1252"))

    system = load_system(source)
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 1)
    area = next(area for area in system.get_components(Area) if area.number == 1)
    interchange = next(
        item for item in system.get_components(AreaInterchange) if item.area.number == 1
    )

    assert bus.area_name == "Area One"
    assert bus.area_component is area
    assert area.area_switch_id == 7
    assert interchange.area is area
    assert interchange.net_interchange == 12.5


def test_ntw_parser_rejects_duplicate_area_numbers(tmp_path: Path) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    area_start = next(
        index for index, line in enumerate(lines) if "BEGIN AREA DATA" in line
    )
    area_end = next(
        index
        for index, line in enumerate(lines[area_start + 1 :], area_start + 1)
        if "END OF AREA DATA" in line
    )
    duplicate_index = next(
        index
        for index in range(area_start + 1, area_end)
        if lines[index].lstrip().startswith("2,")
    )
    lines[duplicate_index] = lines[duplicate_index].replace("2,", "1,", 1)
    source = tmp_path / "duplicate-area.ntw"
    source.write_text("\n".join(lines), encoding="cp1252")

    with pytest.raises(NTWParseError, match="duplicate area 1"):
        load_system(source)


@pytest.mark.parametrize(
    ("to_voltage", "expected"),
    [(105.0, False), (105.001, True), (None, False)],
)
def test_ltc_voltage_threshold_is_strict_and_requires_both_base_voltages(
    to_voltage: float | None, expected: bool
) -> None:
    from_bus = ACBus(name="from", number=1, base_voltage_kv=100.0)
    to_bus = ACBus(name="to", number=2, base_voltage_kv=to_voltage)

    assert exceeds_ltc_voltage_difference_threshold(from_bus, to_bus) is expected


def test_ntw_parser_promotes_line_with_large_terminal_voltage_difference(
    tmp_path: Path,
) -> None:
    lines = _FIXTURE.read_bytes().decode("cp1252").splitlines()
    bus_record = next(index for index, line in enumerate(lines) if "'Bus 5" in line)
    lines[bus_record] = lines[bus_record].replace("230.0000", "220.0000", 1)
    source = tmp_path / "voltage-step.ntw"
    source.write_text("\n".join(lines), encoding="cp1252")

    system = load_system(source)
    transformer = next(
        item
        for item in system.get_components(LTCTransformer)
        if item.from_bus.number == 4 and item.to_bus.number == 5
    )

    assert (
        abs(transformer.from_bus.base_voltage_kv - transformer.to_bus.base_voltage_kv)
        == 10.0
    )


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
