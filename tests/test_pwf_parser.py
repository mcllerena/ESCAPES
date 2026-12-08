"""Tests for the PWF parser."""

from dataclasses import replace
from pathlib import Path

import pytest
from infrasys import System

from escapes import load_system
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Area,
    AreaInterchange,
    BusShuntBank,
    ControllableSeriesCompensator,
    ConverterControl,
    ConverterStation,
    DCBus,
    DCLineData,
    Generator,
    Line,
    LineShuntBank,
    Load,
    LTCTransformer,
    OptionState,
    PhaseShiftingTransformer,
    PowerFlowOption,
    ProgramConstant,
    ShuntBank,
    StaticVARCompensator,
    SwitchedShunt,
    Transformer2W,
    TransformerControl,
    TwoTerminalLCCLine,
)
from escapes.parsers.static.pwf import PWFDocument, PWFParseError, PWFParser
from escapes.system import PowerFlowCase, UnitSystem

_FIXTURES = Path(__file__).parent / "data" / "pwf"
_FIXTURE_NAMES = [
    "d_9nodes.pwf",
    "d_33nodes.pwf",
    "d_33nodes_facts.pwf",
    "d_65nodes.pwf",
    "d_107nodes.pwf",
]


def _minimal_bus_records(*numbers: int) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "number": number,
            "name": f"Bus {number}",
            "type": 0,
            "area": 1,
            "voltage": 1.0,
            "angle": 0.0,
            "voltage_base_group": "A",
            "voltage_limit_group": "A",
            "active_generation": 0.0,
            "reactive_generation": 0.0,
            "min_reactive_generation": None,
            "max_reactive_generation": None,
            "active_load": 0.0,
            "reactive_load": 0.0,
        }
        for number in numbers
    )


def _document_with_sections(**sections: tuple[dict[str, object], ...]) -> PWFDocument:
    return PWFDocument(
        title="Synthetic case",
        sections={"DBAR": _minimal_bus_records(1), **sections},
        raw_sections={},
    )


def _dc_bus_record(number: int, link_number: int) -> dict[str, object]:
    return {
        "number": number,
        "name": f"DC bus {number}",
        "polarity": "+",
        "type": 1,
        "voltage_limit_group": 0,
        "voltage": 600.0,
        "ground_electrode_resistance": 1.0,
        "dc_link_number": link_number,
    }


def _converter_record(number: int, dc_bus: int, mode: str) -> dict[str, object]:
    return {
        "number": number,
        "ac_bus": 1,
        "dc_bus": dc_bus,
        "neutral_bus": None,
        "mode": mode,
        "six_pulse_bridges": 4,
        "current": 2610.0,
        "commutation_reactance": 17.8,
        "secondary_voltage": 127.4,
        "transformer_power": 471.0,
        "reactor_resistance": 0.0,
        "reactor_inductance": 0.0,
        "ccc_capacitance": 0.0,
        "frequency": 60.0,
    }


def _dc_line_record(from_bus: int, to_bus: int) -> dict[str, object]:
    return {
        "from_bus": from_bus,
        "to_bus": to_bus,
        "dcli_circuit": "1",
        "resistance": 10.0,
        "inductance": 0.0,
        "capacity": 9999.0,
    }


def _converter_control_record(number: int) -> dict[str, object]:
    return {
        "number": number,
        "slack": "F",
        "inverter_control_mode": None,
        "converter_control_type": "P",
        "specified_value": 1250.0,
        "current_margin": 10.0,
        "maximum_overcurrent": 9999.0,
        "converter_angle": 15.0,
        "minimum_converter_angle": 5.0,
        "maximum_converter_angle": 84.99,
        "minimum_transformer_tap": 0.925,
        "maximum_transformer_tap": 1.25,
        "transformer_tap_steps": None,
        "dc_voltage_minimum_for_power_control": 0.0,
        "tap_himvar_mode": "975",
        "tap_reduced_voltage_mode": 1.237,
    }


def test_parse_nine_bus_case_into_infrasys_components() -> None:
    system = PWFParser().parse(_FIXTURES / "d_9nodes.pwf")

    assert isinstance(system, System)
    assert isinstance(system, PowerFlowCase)
    assert len(list(system.get_components(ACBus))) == 9
    assert len(list(system.get_components(Generator))) == 2
    assert len(list(system.get_components(Load))) == 5
    assert len(list(system.get_components(Line))) == 8
    assert len(list(system.get_components(Transformer2W))) == 2
    voltage_step_transformers = tuple(system.get_components(LTCTransformer))
    assert len(voltage_step_transformers) == 2
    assert all(
        abs(transformer.from_bus.base_voltage_kv - transformer.to_bus.base_voltage_kv)
        > 5.0
        for transformer in voltage_step_transformers
    )
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    line = next(system.get_components(Line))
    transformer = next(system.get_components(Transformer2W))
    assert all(
        generator.bus is buses[generator.bus.number]
        for generator in system.get_components(Generator)
    )
    assert all(
        load.bus is buses[load.bus.number] for load in system.get_components(Load)
    )
    assert line.from_bus is buses[line.from_bus.number]
    assert line.to_bus is buses[line.to_bus.number]
    assert transformer.tap_pu == 1.0


def test_bus_voltage_uses_schema_scale_and_unit_display_modes() -> None:
    system = PWFParser().parse(_FIXTURES / "d_9nodes.pwf")
    bus = next(bus for bus in system.get_components(ACBus) if bus.number == 1)

    assert system.units is UnitSystem.PER_UNIT
    assert bus.voltage_pu == pytest.approx(1.0)
    assert bus.base_voltage_kv == pytest.approx(13.8)
    assert bus.voltage_limits.min == pytest.approx(0.95)
    assert bus.voltage_limits.max == pytest.approx(1.05)
    assert "voltage_pu='1.0 pu'" in repr(bus)
    bus_2 = next(bus for bus in system.get_components(ACBus) if bus.number == 2)
    assert bus_2.angle_degrees == pytest.approx(-8.4)

    system.units = UnitSystem.NATURAL_UNITS
    assert "voltage_pu='13.8 kV'" in repr(bus)
    system.units = UnitSystem.PER_UNIT


def test_dbar_shunt_is_loaded_and_dbsh_clear_flag_removes_it() -> None:
    bus_record = {
        **_minimal_bus_records(1)[0],
        "capacitor_reactor": 25.0,
    }
    sections: dict[str, tuple[dict[str, object], ...]] = {
        "DBAR": (bus_record,),
    }
    parser = PWFParser()

    bus = next(
        parser.parse(
            PWFDocument(title="Bus shunt", sections=sections, raw_sections={})
        ).get_components(ACBus)
    )
    assert bus.shunt_status
    assert bus.shunt_susceptance == pytest.approx(25.0)

    sections["DBSH"] = (
        {
            "from_bus": 1,
            "to_bus": None,
            "initial_reactive_injection": 0.0,
            "clear_dbar_data": "S",
            "banks": [],
        },
    )
    bus = next(
        parser.parse(
            PWFDocument(title="Cleared bus shunt", sections=sections, raw_sections={})
        ).get_components(ACBus)
    )
    assert not bus.shunt_status
    assert bus.shunt_conductance == pytest.approx(0.0)
    assert bus.shunt_susceptance == pytest.approx(0.0)


@pytest.mark.parametrize("filename", _FIXTURE_NAMES)
def test_parse_bundled_pwf_fixtures(filename: str) -> None:
    system = PWFParser().parse(_FIXTURES / filename)

    assert len(list(system.get_components(ACBus))) > 0


def test_parse_converts_pwf_percent_impedance_to_per_unit() -> None:
    system = PWFParser().parse(_FIXTURES / "d_9nodes.pwf")
    line = next(
        branch
        for branch in system.get_components(Line)
        if branch.from_bus.number == 3 and branch.to_bus.number == 5
    )

    assert line.resistance_pu == pytest.approx(0.017)
    assert line.reactance_pu == pytest.approx(0.092)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("state", "D"),
        ("from_bus_opening", "D"),
        ("to_bus_opening", "D"),
        ("operation", "E"),
    ),
)
def test_dlin_disconnected_circuits_are_unavailable(field: str, value: str) -> None:
    parser = PWFParser()
    document = parser.read(_FIXTURES / "d_9nodes.pwf")
    record = dict(document.sections["DLIN"][0])
    record[field] = value
    records = (record, *document.sections["DLIN"][1:])
    document = replace(
        document,
        sections={**document.sections, "DLIN": records},
    )

    system = parser.parse(document)
    circuit = f"{record['from_bus']}-{record['to_bus']}-{record['dlin_circuit']}"
    branch = next(
        component
        for component_type in (Line, Transformer2W)
        for component in system.get_components(component_type)
        if component.name == circuit
    )

    assert not branch.available


def test_transformer_controlled_bus_resolves_signed_bus_id() -> None:
    system = PWFParser().parse(_FIXTURES / "d_33nodes.pwf")
    transformer = next(
        transformer
        for transformer in system.get_components(LTCTransformer)
        if transformer.from_bus.number == 839 and transformer.to_bus.number == 840
    )
    bus_840 = next(bus for bus in system.get_components(ACBus) if bus.number == 840)

    assert transformer.controlled_bus is bus_840


def test_generator_and_load_power_use_per_unit_and_natural_unit_display() -> None:
    system = PWFParser().parse(_FIXTURES / "d_9nodes.pwf")
    generator = next(system.get_components(Generator))
    load = next(system.get_components(Load))

    assert generator.base_power == pytest.approx(100.0)
    assert generator.active_power == pytest.approx(2.302)
    assert load.active_power == pytest.approx(0.55)
    assert "active_power='2.302 pu'" in repr(generator)

    system.units = UnitSystem.NATURAL_UNITS
    assert "active_power='230.2 MW'" in repr(generator)
    assert "active_power='55.0 MW'" in repr(load)


def test_parser_rejects_malformed_schema_and_pair_records(tmp_path: Path) -> None:
    for index, schema_text in enumerate(
        ("{", "[]", "{}", '{"_dat": {}}', '{"_dat": {"field_order": []}}')
    ):
        schema_path = tmp_path / f"schema-{index}.json"
        schema_path.write_text(schema_text, encoding="utf-8")
        with pytest.raises(PWFParseError):
            PWFParser(schema_path)

    with pytest.raises(PWFParseError, match="exactly two"):
        PWFParser._parse_pair_records("DCTE", [], ["mnemonic"], tmp_path / "case.pwf")
    with pytest.raises(PWFParseError, match="key/value pairs"):
        PWFParser._parse_pair_records(
            "DCTE",
            [(1, "BASE 100 EXTRA")],
            ["mnemonic", "value"],
            tmp_path / "case.pwf",
        )
    with pytest.raises(PWFParseError, match="not numeric"):
        PWFParser._parse_pair_records(
            "DCTE", [(1, "BASE nope")], ["mnemonic", "value"], tmp_path / "case.pwf"
        )


def test_parser_cell_and_implicit_decimal_helpers_cover_edge_cases() -> None:
    parse_cell = PWFParser._parse_cell
    assert parse_cell("name", "", "default", None) == "default"
    assert parse_cell("name", "", "", "MW") is None
    assert parse_cell("controlled_bus", "from bus", None, None) is None
    assert parse_cell("value", "12,5", 0.0, "MW") == pytest.approx(12.5)
    assert parse_cell("text", "raw", None, None) == "raw"
    assert parse_cell("value", "123", 0.0, None, decimal_places=2) == pytest.approx(
        1.23
    )
    assert PWFParser._implicit_decimal_places(None, 1, 5) == 0
    assert PWFParser._implicit_decimal_places("plain text", 1, 5) == 0
    assert (
        PWFParser._implicit_decimal_places(
            "implicit decimal point between columns 2 and 3", 1, 5
        )
        == 3
    )
    with pytest.raises(ValueError, match="does not match"):
        PWFParser._implicit_decimal_places(
            "implicit decimal point between columns 2 and 4", 1, 5
        )
    with pytest.raises(ValueError, match="not an integer"):
        parse_cell("count", "1.5", 0, None)


def test_parser_numeric_and_bus_reference_helpers() -> None:
    bus = ACBus(name="bus-1", number=1)
    buses = {1: bus}

    assert PWFParser._optional_float(None) is None
    assert PWFParser._optional_float("12,5") == pytest.approx(12.5)
    assert PWFParser._dbsh_voltage("DGLT minimum voltage limit") is None
    assert PWFParser._optional_float(True) is None
    assert PWFParser._optional_int(None) is None
    assert PWFParser._scaled_optional_float(2, 10) == 20
    assert PWFParser._per_unit_power(None, 100.0) is None
    assert PWFParser._power_base_mva((), Path("case.pwf")) == 100.0
    assert PWFParser._optional_int(False) is None
    assert PWFParser._positive_int(0, 3) == 3
    assert PWFParser._controlled_bus_reference(None, buses, bus, "bus", Path()) is None
    with pytest.raises(PWFParseError, match="must be numeric"):
        PWFParser._float(True, "field", Path("case.pwf"))
    with pytest.raises(PWFParseError, match="must be an integer"):
        PWFParser._integer(True, "field", Path("case.pwf"))
    assert (
        PWFParser._controlled_bus_reference("from bus", buses, bus, "bus", Path())
        is bus
    )
    assert PWFParser._controlled_bus_reference(0, buses, bus, "bus", Path()) is None
    assert PWFParser._controlled_bus_reference(-1, buses, bus, "bus", Path()) is bus
    with pytest.raises(PWFParseError, match="missing bus"):
        PWFParser._referenced_bus(2, buses, "bus", Path("case.pwf"))
    with pytest.raises(PWFParseError, match="greater than zero"):
        PWFParser._power_base_mva(
            ({"mnemonic": "BASE", "value": 0.0},), Path("case.pwf")
        )


def test_parser_record_helpers_reject_invalid_schema_and_skip_empty_records() -> None:
    parse_record = PWFParser._parse_record

    with pytest.raises(ValueError, match="missing schema"):
        parse_record("", {}, ["field"])
    with pytest.raises(ValueError, match="missing column"):
        parse_record("", {"field": {}}, ["field"])
    with pytest.raises(ValueError, match="invalid column span"):
        parse_record("", {"field": {"column": {"start": 0, "end": 2}}}, ["field"])
    assert (
        parse_record(
            "   ",
            {"field": {"column": {"start": 1, "end": 2}, "default": None}},
            ["field"],
        )
        is None
    )
    assert PWFParser._parse_cell("text", "raw", 0, None) == "raw"
    with pytest.raises(ValueError, match="not an integer"):
        PWFParser._parse_cell("bus", "invalid", None, None)
    with pytest.raises(ValueError, match="not numeric"):
        PWFParser._parse_cell("value", "invalid", None, "MW")


def test_pwf_bus_type_codes_map_to_ac_bus_enums() -> None:
    assert PWFParser._bus_type(0, Path("case.pwf")) is ACBusTypes.PQ
    assert PWFParser._bus_type(1, Path("case.pwf")) is ACBusTypes.PV
    assert PWFParser._bus_type(2, Path("case.pwf")) is ACBusTypes.REF
    assert PWFParser._bus_type(3, Path("case.pwf")) is ACBusTypes.PQ
    with pytest.raises(PWFParseError, match="unsupported DBAR.type 4"):
        PWFParser._bus_type(4, Path("case.pwf"))


def test_per_unit_power_repr_rounds_without_changing_value() -> None:
    bus = ACBus(name="bus-1", number=1)
    generator = Generator(
        name="generator-1",
        bus=bus,
        reactive_power=0.24480000000000002,
        min_reactive_power=0.1,
        max_reactive_power=0.2,
    )
    system = PowerFlowCase(name="test")
    system.add_components(bus, generator)

    assert generator.reactive_power == 0.24480000000000002
    assert "reactive_power='0.2448 pu'" in repr(generator)
    assert generator.reactive_power_limits.min == pytest.approx(0.1)
    assert "min_reactive_power='0.1 pu'" in repr(generator)
    system.units = UnitSystem.NATURAL_UNITS
    assert "min_reactive_power='10.0 MVAr'" in repr(generator)


def test_read_retains_specialized_dopc_rows() -> None:
    document = PWFParser().read(_FIXTURES / "d_33nodes_facts.pwf")

    assert document.title == "Sistema-Teste de 33 Barras - Caso Base"
    assert document.raw_sections["DOPC"]
    assert len(document.sections["DOPC"]) == 19
    assert document.sections["DOPC"][0] == {"option": "QLIM", "state": "L"}
    assert document.sections["DCTE"][0] == {"mnemonic": "BASE", "value": 100.0}
    assert document.sections["DCTE"][1] == {"mnemonic": "DASE", "value": 100.0}


def test_parse_adds_dopc_options_and_dcte_constants_as_components() -> None:
    parser = PWFParser()
    document = parser.read(_FIXTURES / "d_33nodes_facts.pwf")
    system = parser.parse(_FIXTURES / "d_33nodes_facts.pwf")
    options = list(system.get_components(PowerFlowOption))
    constants = list(system.get_components(ProgramConstant))

    assert len(options) == 19
    assert all(option.state is OptionState.ACTIVATED for option in options)
    assert {option.option for option in options} >= {"QLIM", "VLIM", "IANG"}
    assert len(constants) == len(document.sections["DCTE"])
    qlim = next(option for option in options if option.option == "QLIM")
    dase = next(constant for constant in constants if constant.mnemonic == "DASE")
    assert qlim.description == "Enables reactive generation limit control."
    assert dase.description == "Default DC system power base, in MW."
    base = next(constant for constant in constants if constant.mnemonic == "BASE")
    assert base.value == pytest.approx(100.0)


def test_parse_preserves_deactivated_dopc_state(tmp_path: Path) -> None:
    source = (_FIXTURES / "d_33nodes_facts.pwf").read_text(encoding="latin-1")
    pwf_path = tmp_path / "deactivated_option.pwf"
    pwf_path.write_text(source.replace("QLIM L", "QLIM D", 1), encoding="latin-1")

    system = PWFParser().parse(pwf_path)
    qlim = next(
        option
        for option in system.get_components(PowerFlowOption)
        if option.option == "QLIM"
    )

    assert qlim.state is OptionState.DEACTIVATED


def test_detailed_groups_and_bus_aggregates_are_not_double_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = PWFParser()
    document = PWFDocument(
        title="Mixed records",
        sections={
            "DBAR": (
                {
                    "number": 1,
                    "name": "Bus 1",
                    "type": 1,
                    "area": 1,
                    "voltage": 1.0,
                    "angle": 0.0,
                    "active_generation": 99.0,
                    "reactive_generation": 8.0,
                    "min_reactive_generation": -5.0,
                    "max_reactive_generation": 5.0,
                    "active_load": 99.0,
                    "reactive_load": 8.0,
                    "voltage_base_group": "A",
                    "voltage_limit_group": "A",
                },
                {
                    "number": 2,
                    "name": "Bus 2",
                    "type": 1,
                    "area": 1,
                    "voltage": 1.0,
                    "angle": 0.0,
                    "active_generation": 5.0,
                    "reactive_generation": 1.0,
                    "active_load": 3.0,
                    "reactive_load": 2.0,
                    "voltage_base_group": "A",
                    "voltage_limit_group": "A",
                },
            ),
            "DGEI": (
                {
                    "bus": 1,
                    "group": 1,
                    "units": 3,
                    "units_in_operation": 2,
                    "active_generation": 10.0,
                    "reactive_generation": 1.0,
                    "minimum_power": 2.0,
                    "mechanical_limit": 20.0,
                    "minimum_reactive_generation": -3.0,
                    "maximum_reactive_generation": 4.0,
                },
            ),
            "DCAI": (
                {
                    "bus": 1,
                    "group": 1,
                    "total_units": 4,
                    "units_in_operation": 2,
                    "active_power": 12.0,
                    "reactive_power": 6.0,
                },
            ),
            "DCTE": ({"mnemonic": "BASE", "value": 50.0},),
        },
        raw_sections={},
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    system = parser.parse(tmp_path / "case.pwf")
    generators = list(system.get_components(Generator))
    loads = list(system.get_components(Load))
    generator_by_bus = {generator.bus.number: generator for generator in generators}
    load_by_bus = {load.bus.number: load for load in loads}

    assert generator_by_bus[1].base_power == pytest.approx(50.0)
    assert generator_by_bus[1].active_power == pytest.approx(0.4)
    assert generator_by_bus[1].reactive_power == pytest.approx(0.04)
    assert generator_by_bus[1].active_power_limits.min == pytest.approx(0.08)
    assert generator_by_bus[1].active_power_limits.max == pytest.approx(0.8)
    assert generator_by_bus[1].reactive_power_limits.min == pytest.approx(-0.12)
    assert generator_by_bus[1].reactive_power_limits.max == pytest.approx(0.16)
    assert generator_by_bus[2].active_power == pytest.approx(0.1)
    assert load_by_bus[1].active_power == pytest.approx(0.24)
    assert load_by_bus[1].reactive_power == pytest.approx(0.12)
    assert load_by_bus[2].active_power == pytest.approx(0.06)
    assert load_by_bus[2].reactive_power == pytest.approx(0.04)


def test_parse_rejects_missing_bus_references(tmp_path: Path) -> None:
    pwf_path = tmp_path / "missing_bus.pwf"
    pwf_path.write_text(
        "DBAR\n"
        "(Num)OETGb(   nome   )Gl( V)( A)( Pg)( Qg)( Qn)( Qm)(Bc  )( Pl)( Ql)( "
        "Sh)Are(Vf)\n"
        "    1  0 L Bus-1     0 1.00 0.0\n"
        "99999\n"
        "DLIN\n"
        "(De )d O d(Pa )NcEP ( R% )( X% )(Mvar)(Tap)(Tmn)(Tmx)(Phs)(Bc  )(Cn)(Ce)\n"
        "    1         2 1\n"
        "99999\n"
        "FIM\n",
        encoding="latin-1",
    )

    with pytest.raises(PWFParseError, match="references missing bus 2"):
        PWFParser().parse(pwf_path)


def test_parse_rejects_file_without_bus_records(tmp_path: Path) -> None:
    pwf_path = tmp_path / "no_buses.pwf"
    pwf_path.write_text("TITU\nEmpty case\n99999\nFIM\n", encoding="latin-1")

    with pytest.raises(PWFParseError, match="no DBAR bus records"):
        PWFParser().parse(pwf_path)


def test_parse_large_brazilian_case_with_shunts_and_lcc_network(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system = load_system(_FIXTURES / "case01_flow.pwf")

    switched_shunts = list(system.get_components(SwitchedShunt))
    shunt_banks = [bank for shunt in switched_shunts for bank in shunt.banks]
    bus_shunt_banks = list(system.get_components(BusShuntBank))
    line_shunt_banks = list(system.get_components(LineShuntBank))
    assert len(switched_shunts) == 1679
    assert len(shunt_banks) == 1892
    assert len(bus_shunt_banks) == 1217
    assert len(line_shunt_banks) == 675
    first_shunt = switched_shunts[0]
    assert first_shunt.from_bus.number == 56
    assert first_shunt.min_voltage == pytest.approx(0.4)
    assert first_shunt.max_voltage == pytest.approx(1.9)
    first_bank = first_shunt.banks[0]
    assert isinstance(first_bank, ShuntBank)
    assert isinstance(
        first_bank,
        LineShuntBank if first_shunt.to_bus is not None else BusShuntBank,
    )
    assert first_bank.bank_number == 10
    assert first_bank.operation == "A"
    assert first_bank.state == "L"
    assert first_bank.total_units == 2
    assert first_bank.units_in_operation == 1
    assert first_bank.reactive_power_per_unit == pytest.approx(-180.0)
    assert first_bank.mode == "S"
    assert first_bank.ext == {"source_record": "10        2   1  -180. S"}

    areas = {area.number: area for area in system.get_components(Area)}
    interchanges = list(system.get_components(AreaInterchange))
    assert len(areas) == 167
    assert len(interchanges) == 167
    assert all(
        bus.area_component is areas[bus.area] for bus in system.get_components(ACBus)
    )
    assert all(
        interchange.area is areas[interchange.area.number]
        for interchange in interchanges
    )

    assert len(list(system.get_components(PhaseShiftingTransformer))) == 10
    assert len(list(system.get_components(LTCTransformer))) == 7109
    phase_shifter = next(system.get_components(PhaseShiftingTransformer))
    ltc_transformer = next(
        transformer
        for transformer in system.get_components(LTCTransformer)
        if transformer.min_tap_pu is not None
    )
    assert phase_shifter.phase_shift_degrees != 0
    assert ltc_transformer.min_tap_pu is not None
    assert ltc_transformer.max_tap_pu is not None
    assert ltc_transformer.number_of_taps is not None

    assert len(list(system.get_components(ControllableSeriesCompensator))) == 126
    assert len(list(system.get_components(StaticVARCompensator))) == 48
    transformer_controls = tuple(system.get_components(TransformerControl))
    transformers = tuple(system.get_components(Transformer2W))
    assert len(transformer_controls) == 8
    assert all(
        control.transformer is not None
        and any(control.transformer is transformer for transformer in transformers)
        for control in transformer_controls
    )
    assert all(
        isinstance(control.transformer, PhaseShiftingTransformer)
        for control in transformer_controls
    )

    dc_buses = list(system.get_components(DCBus))
    link_data = list(system.get_components(DCLineData))
    converters = list(system.get_components(ConverterStation))
    controls = list(system.get_components(ConverterControl))
    lcc_lines = list(system.get_components(TwoTerminalLCCLine))
    assert len(dc_buses) == 68
    assert len(link_data) == 17
    assert len(converters) == 34
    assert len(controls) == 34
    assert len(lcc_lines) == 17

    line = next(
        line
        for line in lcc_lines
        if line.from_bus.number == 10 and line.to_bus.number == 20
    )
    assert line.rectifier is not None
    assert line.rectifier.mode == "R"
    assert line.rectifier.bridges == 4
    assert line.inverter is not None
    assert line.inverter.mode == "I"
    assert line.rectifier_control is not None
    assert line.inverter_control is not None
    assert line.rectifier_control.converter is line.rectifier
    assert line.inverter_control.converter is line.inverter
    assert line.rectifier_control.power_control_min_dc_voltatge == pytest.approx(0.975)
    assert line.line_data is not None
    assert line.line_data.number == line.from_bus.dc_link_number

    generator = next(
        generator
        for generator in system.get_components(Generator)
        if generator.bus.number == 10
    )
    assert generator.min_active_power == pytest.approx(0.0)
    assert generator.max_active_power == pytest.approx(6.57)

    system.info()
    component_table = capsys.readouterr().out
    for component_type in (
        "BusShuntBank",
        "LineShuntBank",
        "PhaseShiftingTransformer",
        "LTCTransformer",
        "Area",
        "AreaInterchange",
    ):
        assert component_type in component_table


def test_dbsh_reader_reports_malformed_controller_and_bank_records() -> None:
    parser = PWFParser()
    schema = parser._schema
    fields = schema["DBSH"]["fields"]
    field_order = schema["_dat"]["field_order"]["DBSH"]
    controller = "   56            D 0400 1900    56  -180. C         "
    malformed_bank = "10" + " " * 14 + "bad   " + " S"

    with pytest.raises(PWFParseError, match="invalid DBSH controller record"):
        parser._parse_dbsh_records(
            [(1, "bad controller")], fields, field_order, Path("case.pwf")
        )
    with pytest.raises(PWFParseError, match="invalid DBSH bank record"):
        parser._parse_dbsh_records(
            [(1, controller), (2, malformed_bank)],
            fields,
            field_order,
            Path("case.pwf"),
        )


def test_parse_rejects_duplicate_dger_bus(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DGER=({"number": 1}, {"number": 1}),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(PWFParseError, match="duplicate DGER generator bus 1"):
        parser.parse("synthetic.pwf")


def test_parse_rejects_dcli_missing_dc_bus(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(
            {
                "number": 10,
                "name": "DC bus 10",
                "polarity": "+",
                "type": 1,
                "voltage_limit_group": 0,
                "voltage": 600.0,
                "ground_electrode_resistance": 1.0,
                "dc_link_number": 1,
            },
        ),
        DCLI=(
            {
                "from_bus": 10,
                "to_bus": 20,
                "dcli_circuit": "1",
                "resistance": 10.0,
                "inductance": 0.0,
                "capacity": 9999.0,
            },
        ),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(PWFParseError, match="DCLI.to_bus references missing DC bus 20"):
        parser.parse("synthetic.pwf")


def test_parse_rejects_dcli_missing_from_dc_bus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(_dc_bus_record(20, 1),),
        DCLI=(_dc_line_record(10, 20),),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(
        PWFParseError, match="DCLI.from_bus references missing DC bus 10"
    ):
        parser.parse("synthetic.pwf")


def test_parse_rejects_converter_with_missing_dc_bus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1),),
        DCNV=(_converter_record(1, 99, "R"),),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(PWFParseError, match="DCNV.dc_bus references missing DC bus 99"):
        parser.parse("synthetic.pwf")


def test_parse_rejects_converter_with_missing_neutral_bus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    converter = _converter_record(1, 10, "R")
    converter["neutral_bus"] = 99
    document = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1),),
        DCNV=(converter,),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(
        PWFParseError, match="DCNV.neutral_bus references missing DC bus 99"
    ):
        parser.parse("synthetic.pwf")


def test_parse_rejects_duplicate_dc_bus_and_link_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    duplicate_buses = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1), _dc_bus_record(10, 1)),
    )
    monkeypatch.setattr(parser, "read", lambda source: duplicate_buses)

    with pytest.raises(PWFParseError, match="duplicate DCBA bus number 10"):
        parser.parse("synthetic.pwf")

    duplicate_links = _document_with_sections(
        DELO=(
            {
                "number": 1,
                "name": "Link 1",
                "voltage": 600.0,
                "power_base": 1000.0,
                "himvar_mode": "N",
                "state": "L",
            },
            {
                "number": 1,
                "name": "Link 1",
                "voltage": 600.0,
                "power_base": 1000.0,
                "himvar_mode": "N",
                "state": "L",
            },
        ),
    )
    monkeypatch.setattr(parser, "read", lambda source: duplicate_links)

    with pytest.raises(PWFParseError, match="duplicate DELO link number 1"):
        parser.parse("synthetic.pwf")


def test_parse_rejects_duplicate_converter_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    converter = _converter_record(1, 10, "R")
    document = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1),),
        DCNV=(converter, converter),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(PWFParseError, match="duplicate DCNV converter number 1"):
        parser.parse("synthetic.pwf")


def test_parse_rejects_converter_control_without_station(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(
            {
                "number": 10,
                "name": "DC bus 10",
                "polarity": "+",
                "type": 1,
                "voltage_limit_group": 0,
                "voltage": 600.0,
                "ground_electrode_resistance": 1.0,
                "dc_link_number": 1,
            },
        ),
        DCNV=(
            {
                "number": 1,
                "ac_bus": 1,
                "dc_bus": 10,
                "neutral_bus": None,
                "mode": "R",
                "six_pulse_bridges": 4,
                "current": 2610.0,
                "commutation_reactance": 17.8,
                "secondary_voltage": 127.4,
                "transformer_power": 471.0,
                "reactor_resistance": 0.0,
                "reactor_inductance": 0.0,
                "ccc_capacitance": 0.0,
                "frequency": 60.0,
            },
        ),
        DCCV=({"number": 2},),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(
        PWFParseError, match="DCCV.number references missing converter 2"
    ):
        parser.parse("synthetic.pwf")


def test_parse_rejects_duplicate_converter_control_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1),),
        DCNV=(_converter_record(1, 10, "R"),),
        DCCV=(_converter_control_record(1), _converter_control_record(1)),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(PWFParseError, match="duplicate DCCV control number 1"):
        parser.parse("synthetic.pwf")


def test_parse_rejects_lcc_line_without_both_converter_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1), _dc_bus_record(20, 1)),
        DCNV=(_converter_record(1, 10, "R"),),
        DCLI=(_dc_line_record(10, 20),),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(
        PWFParseError, match="exactly one rectifier and one inverter converter"
    ):
        parser.parse("synthetic.pwf")


def test_parse_rejects_lcc_line_across_dc_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = PWFParser()
    document = _document_with_sections(
        DCBA=(_dc_bus_record(10, 1), _dc_bus_record(20, 2)),
        DCNV=(
            _converter_record(1, 10, "R"),
            _converter_record(2, 20, "I"),
        ),
        DCLI=(_dc_line_record(10, 20),),
    )
    monkeypatch.setattr(parser, "read", lambda source: document)

    with pytest.raises(PWFParseError, match="connects different DC links"):
        parser.parse("synthetic.pwf")
