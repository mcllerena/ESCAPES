"""Parser for PWF (powerflow) files."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping, TypedDict

from escapes.constants import (
    DEFAULT_POWER_BASE_MVA,
    IDENTIFIER_FIELDS,
    IMPLICIT_DECIMAL_PATTERN,
    POWER_FLOW_PAIR_SECTIONS,
    PWF_SCHEMA_RESOURCE,
)
from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Area,
    AreaInterchange,
    BaseComponent,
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
from escapes.models.static.enums import OptionState
from escapes.parsers.static._branch_utils import (
    exceeds_ltc_voltage_difference_threshold,
)
from escapes.system import PowerFlowCase

_Record = dict[str, Any]
_PWF_BUS_TYPES = {
    0: ACBusTypes.PQ,
    1: ACBusTypes.PV,
    2: ACBusTypes.REF,
    3: ACBusTypes.PQ,
}
_UNMODELED_SECTION_CODES = {"DCAR"}


class _BranchData(TypedDict):
    name: str
    from_bus: ACBus
    to_bus: ACBus
    circuit: str
    available: bool
    resistance_pu: float
    reactance_pu: float
    susceptance: float
    base_power: float
    susceptance_base: float
    normal_capacity: float | None
    emergency_capacity: float | None
    ext: dict[str, Any]


class PWFParseError(ValueError):
    """Raised when a PWF file cannot be interpreted using its schema."""


@dataclass(frozen=True)
class PWFDocument:
    """Parsed PWF records, including raw lines from specialized sections."""

    title: str
    sections: Mapping[str, tuple[_Record, ...]]
    raw_sections: Mapping[str, tuple[str, ...]]


class PWFParser:
    """Parse schema-driven PWF records into a ``PowerFlowCase``."""

    def __init__(self, schema_path: str | Path | None = None) -> None:
        self._schema_path = Path(schema_path) if schema_path is not None else None
        self._schema = self._load_schema()

    def _load_schema(self) -> dict[str, Any]:
        if self._schema_path is None:
            schema_text = (
                files("escapes")
                .joinpath(*PWF_SCHEMA_RESOURCE)
                .read_text(encoding="utf-8")
            )
        else:
            schema_text = self._schema_path.read_text(encoding="utf-8")
        try:
            schema = json.loads(schema_text)
        except json.JSONDecodeError as exc:
            raise PWFParseError(f"Invalid PWF schema: {exc}") from exc
        if not isinstance(schema, dict) or not isinstance(schema.get("_dat"), dict):
            raise PWFParseError("PWF schema must contain an '_dat' section")
        if not isinstance(schema["_dat"].get("field_order"), dict):
            raise PWFParseError("PWF schema is missing '_dat.field_order'")
        return schema

    def read(self, source: str | Path) -> PWFDocument:
        """Read a PWF file into schema-shaped records without building a System."""
        path = Path(source)
        text = path.read_text(encoding="latin-1")
        field_order = self._schema["_dat"]["field_order"]
        section_codes = set(field_order) | _UNMODELED_SECTION_CODES
        source_sections: dict[str, list[tuple[int, str]]] = {}
        current_section: str | None = None

        for line_number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            token = stripped.split(maxsplit=1)[0]
            if token == "FIM":
                break
            if token in section_codes:
                current_section = token
                source_sections.setdefault(token, [])
                if token == "DOPC" and stripped != token:
                    source_sections[token].append((line_number, line))
                continue
            if current_section is None:
                continue
            if stripped == "99999":
                current_section = None
                continue
            source_sections[current_section].append((line_number, line))

        records: dict[str, tuple[_Record, ...]] = {}
        raw_sections: dict[str, tuple[str, ...]] = {}
        title = ""
        for section, lines in source_sections.items():
            section_schema = self._schema.get(section)
            if not isinstance(section_schema, dict):
                raw_sections[section] = tuple(line for _, line in lines)
                continue
            fields = section_schema.get("fields")
            ordered_fields = field_order.get(section)
            if not isinstance(fields, dict) or not isinstance(ordered_fields, list):
                raw_sections[section] = tuple(line for _, line in lines)
                continue
            if section in POWER_FLOW_PAIR_SECTIONS:
                raw_sections[section] = tuple(line for _, line in lines)
                parsed_records = self._parse_pair_records(
                    section, lines, ordered_fields, path
                )
            elif section == "DBSH":
                raw_sections[section] = tuple(line for _, line in lines)
                parsed_records = self._parse_dbsh_records(
                    lines, fields, ordered_fields, path
                )
            else:
                parsed_records = []
                for line_number, line in lines:
                    if line.lstrip().startswith("("):
                        continue
                    try:
                        record = self._parse_record(line, fields, ordered_fields)
                    except (TypeError, ValueError) as exc:
                        raise PWFParseError(
                            f"{path}:{line_number}: invalid {section} record: {exc}"
                        ) from exc
                    if record is None:
                        continue
                    parsed_records.append(record)
            if parsed_records:
                records[section] = tuple(parsed_records)
                if section == "TITU":
                    title = str(parsed_records[0].get("title_line", "")).strip()

        return PWFDocument(title=title, sections=records, raw_sections=raw_sections)

    @classmethod
    def _parse_dbsh_records(
        cls,
        lines: list[tuple[int, str]],
        fields: dict[str, Any],
        ordered_fields: list[str],
        path: Path,
    ) -> list[_Record]:
        records: list[_Record] = []
        current_record: _Record | None = None
        reading_banks = False
        for line_number, line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("("):
                continue
            if stripped.upper() == "FBAN":
                reading_banks = False
                continue
            if reading_banks:
                assert current_record is not None
                try:
                    current_record["banks"].append(
                        cls._parse_dbsh_bank(line, len(records) - 1)
                    )
                except (TypeError, ValueError) as exc:
                    raise PWFParseError(
                        f"{path}:{line_number}: invalid DBSH bank record: {exc}"
                    ) from exc
                continue

            try:
                current_record = cls._parse_record(line, fields, ordered_fields)
            except (TypeError, ValueError) as exc:
                raise PWFParseError(
                    f"{path}:{line_number}: invalid DBSH controller record: {exc}"
                ) from exc
            if current_record is None:
                continue
            current_record["banks"] = []
            records.append(current_record)
            reading_banks = True
        return records

    @classmethod
    def _parse_dbsh_bank(cls, line: str, parent_record_index: int) -> _Record:
        return {
            "parent_record_index": parent_record_index,
            "bank_number": cls._parse_cell("bank_number", line[0:2].strip(), "", None),
            "operation": cls._parse_cell("operation", line[4:5].strip(), "A", None),
            "state": cls._parse_cell("state", line[6:7].strip(), "L", None),
            "total_units": cls._parse_cell("total_units", line[8:11].strip(), 1, None),
            "units_in_operation": cls._parse_cell(
                "units_in_operation", line[12:15].strip(), 1, None
            ),
            "reactive_power_per_unit": cls._parse_cell(
                "reactive_power_per_unit", line[16:22].strip(), 0.0, "MVAr"
            ),
            "mode": line[23:24].strip() or None,
            "source_record": line,
        }

    @staticmethod
    def _parse_pair_records(
        section: str,
        lines: list[tuple[int, str]],
        ordered_fields: list[str],
        path: Path,
    ) -> list[_Record]:
        if len(ordered_fields) != 2:
            raise PWFParseError(
                f"{path}: {section} schema must define exactly two pair fields"
            )
        key_field, value_field = ordered_fields
        records: list[_Record] = []
        for line_number, line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("("):
                continue
            if section == "DOPC" and stripped.upper().startswith("DOPC "):
                continue

            tokens = stripped.split()
            if len(tokens) % 2:
                raise PWFParseError(
                    f"{path}:{line_number}: {section} record must contain "
                    "key/value pairs"
                )
            for index in range(0, len(tokens), 2):
                key = tokens[index].upper()
                raw_value = tokens[index + 1]
                if section == "DCTE":
                    try:
                        value: Any = float(raw_value.replace(",", "."))
                    except ValueError as exc:
                        raise PWFParseError(
                            f"{path}:{line_number}: DCTE.{key} value "
                            f"{raw_value!r} is not numeric"
                        ) from exc
                else:
                    value = raw_value.upper()
                records.append({key_field: key, value_field: value})
        return records

    @staticmethod
    def _parse_record(
        line: str,
        fields: dict[str, Any],
        ordered_fields: list[str],
    ) -> _Record | None:
        record: _Record = {}
        for field_name in ordered_fields:
            field_schema = fields.get(field_name)
            if not isinstance(field_schema, dict):
                raise ValueError(f"missing schema for field '{field_name}'")
            column = field_schema.get("column")
            if not isinstance(column, dict):
                raise ValueError(f"missing column definition for '{field_name}'")
            start = column.get("start")
            end = column.get("end")
            if not isinstance(start, int) or not isinstance(end, int) or start < 1:
                raise ValueError(f"invalid column span for '{field_name}'")
            cell = line[start - 1 : end].strip()
            description = field_schema.get("description", "")
            decimal_places = PWFParser._implicit_decimal_places(description, start, end)
            record[field_name] = PWFParser._parse_cell(
                field_name,
                cell,
                field_schema.get("default"),
                field_schema.get("unit"),
                decimal_places,
            )

        first_field = ordered_fields[0]
        if first_field in record and record[first_field] in (None, ""):
            return None
        return record

    @staticmethod
    def _parse_cell(
        field_name: str,
        cell: str,
        default: Any,
        unit: Any,
        decimal_places: int = 0,
    ) -> Any:
        if not cell:
            if unit is not None and default == "":
                return None
            return default
        if field_name in IDENTIFIER_FIELDS:
            try:
                return int(cell)
            except ValueError:
                if field_name == "controlled_bus" and cell.lower() == "from bus":
                    return None
                raise ValueError(f"'{cell}' is not an integer for {field_name}")
        if unit is not None or isinstance(default, (int, float)) or decimal_places:
            try:
                value = float(cell.replace(",", "."))
            except ValueError:
                if unit is None:
                    return cell
                raise ValueError(f"'{cell}' is not numeric for {field_name}")
            if decimal_places and "." not in cell and "," not in cell:
                value /= 10**decimal_places
            if (
                isinstance(default, int)
                and not isinstance(default, bool)
                and decimal_places == 0
            ):
                if not value.is_integer():
                    raise ValueError(f"'{cell}' is not an integer for {field_name}")
                return int(value)
            return value
        return cell

    @staticmethod
    def _implicit_decimal_places(description: Any, start: int, end: int) -> int:
        if not isinstance(description, str):
            return 0
        match = IMPLICIT_DECIMAL_PATTERN.search(description)
        if match is None:
            return 0
        decimal_column = int(match.group(1))
        following_column = int(match.group(2))
        if following_column != decimal_column + 1 or not start <= decimal_column < end:
            raise ValueError("implicit decimal point does not match the column span")
        return end - decimal_column

    def parse(self, source: str | Path | PWFDocument) -> PowerFlowCase:
        """Read a PWF file and convert its AC network into a ``PowerFlowCase``."""
        if isinstance(source, PWFDocument):
            path = Path("<in-memory PWF document>")
            document = source
        else:
            path = Path(source)
            document = self.read(path)
        bus_records = document.sections.get("DBAR", ())
        if not bus_records:
            raise PWFParseError(f"{path}: no DBAR bus records found")
        power_base_mva = self._power_base_mva(document.sections.get("DCTE", ()), path)
        dopc_schema = self._schema.get("DOPC", {})
        dcte_schema = self._schema.get("DCTE", {})
        option_descriptions = (
            dopc_schema.get("options", {}) if isinstance(dopc_schema, dict) else {}
        )
        constant_descriptions = (
            dcte_schema.get("constants", {}) if isinstance(dcte_schema, dict) else {}
        )

        base_voltages = {
            self._key(record.get("group")): self._optional_float(record.get("voltage"))
            for record in document.sections.get("DGBT", ())
        }
        voltage_limits = {
            self._key(record.get("group")): record
            for record in document.sections.get("DGLT", ())
        }
        area_records = document.sections.get("DARE", ())
        area_components: dict[int, Area] = {}
        for record in area_records:
            area_number = self._integer(
                record.get("area_number"), "DARE.area_number", path
            )
            if area_number in area_components:
                raise PWFParseError(f"{path}: duplicate DARE area number {area_number}")
            area_name = str(record.get("name", "")).strip() or f"Area {area_number}"
            area_components[area_number] = Area(name=area_name, number=area_number)

        buses: dict[int, ACBus] = {}
        for record in bus_records:
            number = self._integer(record.get("number"), "DBAR.number", path)
            if number in buses:
                raise PWFParseError(f"{path}: duplicate DBAR bus number {number}")
            base_group = self._key(record.get("voltage_base_group"))
            limit_group = self._key(record.get("voltage_limit_group"))
            limits = voltage_limits.get(limit_group, {})
            raw_name = str(record.get("name", "")).strip()
            area_number = self._integer(record.get("area"), "DBAR.area", path)
            capacitor_reactor = self._float(
                record.get("capacitor_reactor", 0.0),
                "DBAR.capacitor_reactor",
                path,
            )
            buses[number] = ACBus(
                name=raw_name or f"Bus {number}",
                number=number,
                bus_type=self._bus_type(record.get("type"), path),
                area=area_number,
                voltage_pu=self._float(record.get("voltage"), "DBAR.voltage", path),
                angle_degrees=self._float(record.get("angle"), "DBAR.angle", path),
                base_voltage_kv=base_voltages.get(base_group),
                min_voltage_pu=self._optional_float(
                    limits.get("minimum_voltage_limit")
                ),
                max_voltage_pu=self._optional_float(
                    limits.get("maximum_voltage_limit")
                ),
                area_name=area_components[area_number].name
                if area_number in area_components
                else None,
                area_component=area_components.get(area_number),
                shunt_status=not math.isclose(capacitor_reactor, 0.0, abs_tol=1e-12),
                shunt_susceptance=capacitor_reactor,
                available=str(record.get("state", "L")).strip().upper() != "D",
                ext=self._source_ext("DBAR", record),
            )

        components: list[BaseComponent] = [
            *area_components.values(),
            *buses.values(),
        ]
        for record in area_records:
            area_number = self._integer(
                record.get("area_number"), "DARE.area_number", path
            )
            components.append(
                AreaInterchange(
                    name=f"area-interchange-{area_number}",
                    area=area_components[area_number],
                    net_interchange=self._float(
                        record.get("net_interchange"),
                        "DARE.net_interchange",
                        path,
                    ),
                    min_net_interchange=self._float(
                        record.get("minimum_net_interchange"),
                        "DARE.minimum_net_interchange",
                        path,
                    ),
                    max_net_interchange=self._float(
                        record.get("maximum_net_interchange"),
                        "DARE.maximum_net_interchange",
                        path,
                    ),
                    ext=self._source_ext("DARE", record),
                )
            )
        dger_by_bus: dict[int, _Record] = {}
        for record in document.sections.get("DGER", ()):
            number = self._integer(record.get("number"), "DGER.number", path)
            self._referenced_bus(number, buses, "DGER.number", path)
            if number in dger_by_bus:
                raise PWFParseError(f"{path}: duplicate DGER generator bus {number}")
            dger_by_bus[number] = record
        for index, record in enumerate(document.sections.get("DOPC", ()), start=1):
            option = str(record.get("option", "")).strip().upper()
            state_value = record.get("state")
            try:
                state = OptionState(state_value)
            except ValueError as exc:
                raise PWFParseError(
                    f"{path}: invalid DOPC state {state_value!r} for {option!r}"
                ) from exc
            components.append(
                PowerFlowOption(
                    name=f"{option}-{index}",
                    option=option,
                    state=state,
                    description=option_descriptions.get(option),
                    ext=self._source_ext("DOPC", record),
                )
            )
        for index, record in enumerate(document.sections.get("DCTE", ()), start=1):
            mnemonic = str(record.get("mnemonic", "")).strip().upper()
            components.append(
                ProgramConstant(
                    name=f"{mnemonic}-{index}",
                    mnemonic=mnemonic,
                    value=self._float(record.get("value"), f"DCTE.{mnemonic}", path),
                    description=constant_descriptions.get(mnemonic),
                    ext=self._source_ext("DCTE", record),
                )
            )

        generator_records = document.sections.get("DGEI", ())
        detailed_generator_buses: set[int] = set()
        if generator_records:
            for record in generator_records:
                bus = self._referenced_bus(record.get("bus"), buses, "DGEI.bus", path)
                detailed_generator_buses.add(bus.number)
                total_units = self._positive_int(record.get("units"), default=1)
                online_units = self._positive_int(
                    record.get("units_in_operation"), default=total_units
                )
                group = record.get("group", "")
                suffix = str(group).strip() or "1"
                components.append(
                    Generator(
                        name=f"{bus.name}-generator-{suffix}",
                        bus=bus,
                        active_power=(
                            self._float(
                                record.get("active_generation"),
                                "DGEI.active_generation",
                                path,
                            )
                            * online_units
                            / power_base_mva
                        ),
                        active_power_base=power_base_mva,
                        reactive_power=(
                            self._float(
                                record.get("reactive_generation"),
                                "DGEI.reactive_generation",
                                path,
                            )
                            * online_units
                            / power_base_mva
                        ),
                        reactive_power_base=power_base_mva,
                        min_active_power=self._per_unit_power(
                            self._scaled_optional_float(
                                record.get("minimum_power"), online_units
                            ),
                            power_base_mva,
                        ),
                        max_active_power=self._per_unit_power(
                            self._scaled_optional_float(
                                record.get("mechanical_limit"), online_units
                            ),
                            power_base_mva,
                        ),
                        min_reactive_power=self._per_unit_power(
                            self._scaled_optional_float(
                                record.get("minimum_reactive_generation"),
                                online_units,
                            ),
                            power_base_mva,
                        ),
                        max_reactive_power=self._per_unit_power(
                            self._scaled_optional_float(
                                record.get("maximum_reactive_generation"),
                                online_units,
                            ),
                            power_base_mva,
                        ),
                        base_power=power_base_mva,
                        total_units=total_units,
                        units_in_operation=online_units,
                        **self._dger_generator_fields(dger_by_bus.get(bus.number)),
                        ext={
                            **self._source_ext("DGEI", record),
                            "dger_record": dger_by_bus.get(bus.number),
                        },
                    )
                )
        for record in bus_records:
            bus_number = self._integer(record.get("number"), "DBAR.number", path)
            if bus_number in detailed_generator_buses:
                continue
            active = self._float(
                record.get("active_generation"), "DBAR.active_generation", path
            )
            reactive = self._float(
                record.get("reactive_generation"), "DBAR.reactive_generation", path
            )
            dger_record = dger_by_bus.get(bus_number)
            if (
                not active
                and not reactive
                and not record.get("type")
                and not dger_record
            ):
                continue
            components.append(
                Generator(
                    name=f"{buses[bus_number].name}-generator",
                    bus=buses[bus_number],
                    active_power=active / power_base_mva,
                    reactive_power=reactive / power_base_mva,
                    min_active_power=self._per_unit_power(
                        self._optional_float(
                            dger_record.get("min_active_generation")
                            if dger_record
                            else None
                        ),
                        power_base_mva,
                    ),
                    max_active_power=self._per_unit_power(
                        self._optional_float(
                            dger_record.get("max_active_generation")
                            if dger_record
                            else None
                        ),
                        power_base_mva,
                    ),
                    active_power_base=power_base_mva,
                    reactive_power_base=power_base_mva,
                    min_reactive_power=self._per_unit_power(
                        self._optional_float(record.get("min_reactive_generation")),
                        power_base_mva,
                    ),
                    max_reactive_power=self._per_unit_power(
                        self._optional_float(record.get("max_reactive_generation")),
                        power_base_mva,
                    ),
                    base_power=power_base_mva,
                    **self._dger_generator_fields(dger_record),
                    ext={
                        **self._source_ext("DBAR", record),
                        "dger_record": dger_record,
                    },
                )
            )

        load_records = document.sections.get("DCAI", ())
        detailed_load_buses: set[int] = set()
        if load_records:
            for record in load_records:
                bus = self._referenced_bus(record.get("bus"), buses, "DCAI.bus", path)
                detailed_load_buses.add(bus.number)
                total_units = self._positive_int(record.get("total_units"), default=1)
                online_units = self._positive_int(
                    record.get("units_in_operation"), default=total_units
                )
                group = record.get("group")
                components.append(
                    Load(
                        name=f"{bus.name}-load-{group}",
                        bus=bus,
                        active_power=self._float(
                            record.get("active_power"), "DCAI.active_power", path
                        )
                        / power_base_mva,
                        reactive_power=self._float(
                            record.get("reactive_power"), "DCAI.reactive_power", path
                        )
                        / power_base_mva,
                        base_power=power_base_mva,
                        active_power_base=power_base_mva,
                        reactive_power_base=power_base_mva,
                        group=group if isinstance(group, (int, str)) else None,
                        total_units=total_units,
                        units_in_operation=online_units,
                        ext=self._source_ext("DCAI", record),
                    )
                )
        for record in bus_records:
            bus_number = self._integer(record.get("number"), "DBAR.number", path)
            if bus_number in detailed_load_buses:
                continue
            active = self._float(record.get("active_load"), "DBAR.active_load", path)
            reactive = self._float(
                record.get("reactive_load"), "DBAR.reactive_load", path
            )
            if not active and not reactive:
                continue
            components.append(
                Load(
                    name=f"{buses[bus_number].name}-load",
                    bus=buses[bus_number],
                    active_power=active / power_base_mva,
                    reactive_power=reactive / power_base_mva,
                    base_power=power_base_mva,
                    active_power_base=power_base_mva,
                    reactive_power_base=power_base_mva,
                    ext=self._source_ext("DBAR", record),
                )
            )

        for record in document.sections.get("DLIN", ()):
            from_bus = self._referenced_bus(
                record.get("from_bus"), buses, "DLIN.from_bus", path
            )
            to_bus = self._referenced_bus(
                record.get("to_bus"), buses, "DLIN.to_bus", path
            )
            raw_tap = self._optional_float(record.get("tap"))
            tap = raw_tap if raw_tap is not None else 1.0
            min_tap = self._optional_float(record.get("tap_minimum"))
            max_tap = self._optional_float(record.get("tap_maximum"))
            # ANAREDE's positive Phs advances the from-bus side; the model
            # follows the MATPOWER convention, where positive delays it.
            phase_shift = -self._float(
                record.get("phase_shift"), "DLIN.phase_shift", path
            )
            from_base = from_bus.base_voltage_kv
            to_base = to_bus.base_voltage_kv
            has_voltage_change = (
                from_base is not None
                and to_base is not None
                and not math.isclose(from_base, to_base, rel_tol=1e-6)
            )
            has_ltc_voltage_difference = exceeds_ltc_voltage_difference_threshold(
                from_bus, to_bus
            )
            has_tap_limits = min_tap is not None or max_tap is not None
            has_phase_shift = not math.isclose(phase_shift, 0.0, abs_tol=1e-9)
            is_transformer = (
                has_voltage_change or raw_tap is not None or has_phase_shift
            )
            circuit = str(record.get("dlin_circuit", "")).strip() or "1"
            common: _BranchData = {
                "name": f"{from_bus.number}-{to_bus.number}-{circuit}",
                "from_bus": from_bus,
                "to_bus": to_bus,
                "circuit": circuit,
                "available": (
                    str(record.get("state", "L")).strip().upper() != "D"
                    and str(record.get("from_bus_opening", "L")).strip().upper() != "D"
                    and str(record.get("to_bus_opening", "L")).strip().upper() != "D"
                    and str(record.get("operation", "A")).strip().upper()
                    not in {"E", "1"}
                ),
                "resistance_pu": self._float(
                    record.get("resistance"), "DLIN.resistance", path
                )
                / 100.0,
                "reactance_pu": self._float(
                    record.get("reactance"), "DLIN.reactance", path
                )
                / 100.0,
                "susceptance": self._float(
                    record.get("susceptance"), "DLIN.susceptance", path
                )
                / power_base_mva,
                "base_power": power_base_mva,
                "susceptance_base": power_base_mva,
                "normal_capacity": self._per_unit_power(
                    self._optional_float(record.get("normal_capacity")),
                    power_base_mva,
                ),
                "emergency_capacity": self._per_unit_power(
                    self._optional_float(record.get("emergency_capacity")),
                    power_base_mva,
                ),
                "ext": self._source_ext("DLIN", record),
            }
            if has_tap_limits:
                components.append(
                    LTCTransformer(
                        **common,
                        min_tap_pu=min_tap,
                        max_tap_pu=max_tap,
                        tap_pu=tap,
                        number_of_taps=self._optional_int(record.get("number_of_taps")),
                        controlled_bus=self._controlled_bus_reference(
                            record.get("controlled_bus"),
                            buses,
                            from_bus,
                            "DLIN.controlled_bus",
                            path,
                        ),
                    )
                )
            elif has_phase_shift:
                components.append(
                    PhaseShiftingTransformer(
                        **common,
                        tap_pu=tap,
                        phase_shift_degrees=phase_shift,
                    )
                )
            elif has_ltc_voltage_difference:
                components.append(
                    LTCTransformer(
                        **common,
                        tap_pu=tap,
                    )
                )
            elif is_transformer:
                components.append(
                    Transformer2W(
                        **common,
                        tap_pu=tap,
                    )
                )
            else:
                components.append(Line(**common))

        for record in document.sections.get("DBSH", ()):
            from_bus = self._referenced_bus(
                record.get("from_bus"), buses, "DBSH.from_bus", path
            )
            to_bus_value = record.get("to_bus")
            to_bus = (
                self._referenced_bus(to_bus_value, buses, "DBSH.to_bus", path)
                if to_bus_value not in (None, "")
                else None
            )
            controlled_bus = self._controlled_bus_reference(
                record.get("controlled_bus"),
                buses,
                from_bus,
                "DBSH.controlled_bus",
                path,
            )
            if str(record.get("clear_dbar_data", "N")).strip().upper() == "S":
                from_bus.shunt_status = False
                from_bus.shunt_conductance = 0.0
                from_bus.shunt_susceptance = 0.0
            extremity_bus = self._controlled_bus_reference(
                record.get("extremity_bus"),
                buses,
                from_bus,
                "DBSH.extremity_bus",
                path,
            )
            bank_records = record.get("banks", [])
            shunt_name = (
                f"switched-shunt-{from_bus.number}-"
                f"{to_bus.number if to_bus else 'bus'}-"
                f"{str(record.get('dbsh_circuit', '1')).strip() or '1'}"
            )
            bank_components: list[ShuntBank] = []
            for bank_index, bank in enumerate(bank_records, start=1):
                bank_number = self._integer(
                    bank.get("bank_number"), "DBSH_BANK.bank_number", path
                )
                bank_state = str(bank.get("state", "L")).strip().upper()
                bank_type = LineShuntBank if to_bus is not None else BusShuntBank
                bank_components.append(
                    bank_type(
                        name=f"{shunt_name}-bank-{bank_number}-{bank_index}",
                        bank_number=bank_number,
                        operation=str(bank.get("operation", "A")).strip().upper(),
                        state=bank_state,
                        available=bank_state != "D",
                        total_units=self._integer(
                            bank.get("total_units"), "DBSH_BANK.total_units", path
                        ),
                        units_in_operation=self._integer(
                            bank.get("units_in_operation"),
                            "DBSH_BANK.units_in_operation",
                            path,
                        ),
                        reactive_power_per_unit=self._float(
                            bank.get("reactive_power_per_unit"),
                            "DBSH_BANK.reactive_power_per_unit",
                            path,
                        ),
                        mode=bank.get("mode"),
                        ext={"source_record": bank.get("source_record", "")},
                    )
                )
            components.extend(bank_components)
            components.append(
                SwitchedShunt(
                    name=shunt_name,
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=str(record.get("dbsh_circuit", "1")).strip() or "1",
                    control_mode=str(record.get("control_mode", "C")),
                    min_voltage=self._dbsh_voltage(record.get("minimum_voltage")),
                    max_voltage=self._dbsh_voltage(record.get("maximum_voltage")),
                    controlled_bus=controlled_bus,
                    initial_reactive_injection=self._float(
                        record.get("initial_reactive_injection"),
                        "DBSH.initial_reactive_injection",
                        path,
                    ),
                    control_type=str(record.get("control_type", "C")),
                    clear_dbar_data=str(record.get("clear_dbar_data", "N")),
                    extremity_bus=extremity_bus,
                    banks=bank_components,
                    ext=self._source_ext("DBSH", record),
                )
            )

        for record in document.sections.get("DCSC", ()):
            from_bus = self._referenced_bus(
                record.get("from_bus"), buses, "DCSC.from_bus", path
            )
            to_bus = self._referenced_bus(
                record.get("to_bus"), buses, "DCSC.to_bus", path
            )
            state = str(record.get("state", "L")).strip().upper()
            components.append(
                ControllableSeriesCompensator(
                    name=(
                        f"csc-{from_bus.number}-{to_bus.number}-"
                        f"{str(record.get('dcsc_circuit', '1')).strip() or '1'}"
                    ),
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=str(record.get("dcsc_circuit", "1")).strip() or "1",
                    state=state,
                    available=state != "D",
                    owner=str(record.get("owner", "F")),
                    bypass=str(record.get("bypass", "D")),
                    min_reactance=self._float(
                        record.get("min_reactance"), "DCSC.min_reactance", path
                    ),
                    max_reactance=self._float(
                        record.get("max_reactance"), "DCSC.max_reactance", path
                    ),
                    initial_reactance=self._optional_float(
                        record.get("initial_reactance")
                    ),
                    control_mode=str(record.get("control_mode", "X")),
                    specified_value=self._optional_float(record.get("specified_value")),
                    measurement_bus=self._controlled_bus_reference(
                        record.get("measurement_terminal"),
                        buses,
                        from_bus,
                        "DCSC.measurement_terminal",
                        path,
                    ),
                    number_of_stages=self._optional_int(record.get("number_of_stages")),
                    capacity=self._float(
                        record.get("dcsc_capacity"), "DCSC.dcsc_capacity", path
                    ),
                    ext=self._source_ext("DCSC", record),
                )
            )

        for record in document.sections.get("DCER", ()):
            bus = self._referenced_bus(record.get("bus"), buses, "DCER.bus", path)
            controlled_bus_value = record.get("controlled_bus")
            controlled_bus = (
                self._referenced_bus(
                    controlled_bus_value, buses, "DCER.controlled_bus", path
                )
                if controlled_bus_value not in (None, "")
                else None
            )
            group = self._integer(record.get("group"), "DCER.group", path)
            components.append(
                StaticVARCompensator(
                    name=f"svc-{bus.number}-{group}",
                    bus=bus,
                    group=group,
                    units=self._positive_int(record.get("units"), default=1),
                    controlled_bus=controlled_bus,
                    slope=self._optional_float(record.get("slope")),
                    reactive_generation=self._optional_float(
                        record.get("reactive_generation")
                    ),
                    min_reactive_generation=self._optional_float(
                        record.get("min_reactive_generation")
                    ),
                    max_reactive_generation=self._optional_float(
                        record.get("max_reactive_generation")
                    ),
                    control_mode=str(record.get("control_mode", "I")),
                    state=str(record.get("state", "L")),
                    available=str(record.get("state", "L")).upper() != "D",
                    ext=self._source_ext("DCER", record),
                )
            )

        transformers_by_key: dict[tuple[int, int, str], list[Transformer2W]] = {}
        for component in components:
            if not isinstance(component, Transformer2W):
                continue
            key = self._transformer_reference_key(
                component.from_bus, component.to_bus, component.circuit
            )
            transformers_by_key.setdefault(key, []).append(component)

        for record in document.sections.get("DCTR", ()):
            from_bus = self._referenced_bus(
                record.get("from_bus"), buses, "DCTR.from_bus", path
            )
            to_bus = self._referenced_bus(
                record.get("to_bus"), buses, "DCTR.to_bus", path
            )
            circuit = str(record.get("dctr_circuit", "1")).strip() or "1"
            key = self._transformer_reference_key(from_bus, to_bus, circuit)
            matches = transformers_by_key.get(key, [])
            if not matches:
                raise PWFParseError(
                    f"{path}: DCTR references no transformer for buses "
                    f"{from_bus.number}-{to_bus.number} circuit {circuit}"
                )
            if len(matches) > 1:
                raise PWFParseError(
                    f"{path}: DCTR reference for buses "
                    f"{from_bus.number}-{to_bus.number} circuit {circuit} "
                    "matches multiple transformers"
                )
            components.append(
                TransformerControl(
                    name=(
                        f"transformer-control-{from_bus.number}-{to_bus.number}-"
                        f"{circuit}"
                    ),
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=circuit,
                    transformer=matches[0],
                    min_voltage=self._optional_float(record.get("minimum_voltage")),
                    max_voltage=self._optional_float(record.get("maximum_voltage")),
                    voltage_control_type=str(record.get("voltage_control_type", "C")),
                    phase_mode=str(record.get("phase_mode", "C")),
                    # Negated and swapped into the model phase-shift convention.
                    min_phase_shift=self._negated(
                        self._optional_float(record.get("maximum_phase_shift"))
                    ),
                    max_phase_shift=self._negated(
                        self._optional_float(record.get("minimum_phase_shift"))
                    ),
                    phase_control_type=str(record.get("phase_control_type", "F")),
                    specified_value=self._optional_float(record.get("specified_value")),
                    measurement_bus=self._controlled_bus_reference(
                        record.get("measurement_terminal"),
                        buses,
                        from_bus,
                        "DCTR.measurement_terminal",
                        path,
                    ),
                    number_of_taps=self._positive_int(
                        record.get("number_of_taps"), default=99
                    ),
                    curve_id=str(record.get("curve_id", "")).strip() or None,
                    ext=self._source_ext("DCTR", record),
                )
            )

        dc_buses: dict[int, DCBus] = {}
        for record in document.sections.get("DCBA", ()):
            number = self._integer(record.get("number"), "DCBA.number", path)
            if number in dc_buses:
                raise PWFParseError(f"{path}: duplicate DCBA bus number {number}")
            name = str(record.get("name", "")).strip()
            bus = DCBus(
                name=name or f"DC bus {number}",
                number=number,
                polarity=str(record.get("polarity", "0")),
                bus_type=self._integer(record.get("type"), "DCBA.type", path),
                voltage_limit_group=self._integer(
                    record.get("voltage_limit_group"), "DCBA.voltage_limit_group", path
                ),
                voltage=self._optional_float(record.get("voltage")),
                ground_electrode_resistance=self._optional_float(
                    record.get("ground_electrode_resistance")
                ),
                dc_link_number=self._integer(
                    record.get("dc_link_number"), "DCBA.dc_link_number", path
                ),
                ext=self._source_ext("DCBA", record),
            )
            dc_buses[number] = bus
            components.append(bus)

        dc_link_data: dict[int, DCLineData] = {}
        for record in document.sections.get("DELO", ()):
            number = self._integer(record.get("number"), "DELO.number", path)
            if number in dc_link_data:
                raise PWFParseError(f"{path}: duplicate DELO link number {number}")
            state = str(record.get("state", "L")).strip().upper()
            link_data = DCLineData(
                name=str(record.get("name", "")).strip() or f"DC link {number}",
                number=number,
                voltage=self._optional_float(record.get("voltage")),
                power_base=self._optional_float(record.get("power_base")),
                himvar_mode=str(record.get("himvar_mode", "N")),
                state=state,
                available=state != "D",
                ext=self._source_ext("DELO", record),
            )
            dc_link_data[number] = link_data
            components.append(link_data)

        converter_stations: dict[int, ConverterStation] = {}
        stations_by_dc_bus: dict[int, list[ConverterStation]] = {}
        for record in document.sections.get("DCNV", ()):
            number = self._integer(record.get("number"), "DCNV.number", path)
            if number in converter_stations:
                raise PWFParseError(f"{path}: duplicate DCNV converter number {number}")
            ac_bus = self._referenced_bus(
                record.get("ac_bus"), buses, "DCNV.ac_bus", path
            )
            dc_bus_number = self._integer(record.get("dc_bus"), "DCNV.dc_bus", path)
            if dc_bus_number not in dc_buses:
                raise PWFParseError(
                    f"{path}: DCNV.dc_bus references missing DC bus {dc_bus_number}"
                )
            neutral_number = self._optional_int(record.get("neutral_bus"))
            neutral_bus = None
            if neutral_number:
                if neutral_number not in dc_buses:
                    raise PWFParseError(
                        f"{path}: DCNV.neutral_bus references missing DC bus "
                        f"{neutral_number}"
                    )
                neutral_bus = dc_buses[neutral_number]
            station = ConverterStation(
                name=f"converter-{number}",
                number=number,
                ac_bus=ac_bus,
                dc_bus=dc_buses[dc_bus_number],
                neutral_bus=neutral_bus,
                mode=str(record.get("mode", "")).strip().upper(),
                bridges=self._integer(
                    record.get("six_pulse_bridges"), "DCNV.six_pulse_bridges", path
                ),
                current=self._float(record.get("current"), "DCNV.current", path),
                commutation_reactance=self._float(
                    record.get("commutation_reactance"),
                    "DCNV.commutation_reactance",
                    path,
                ),
                secondary_voltage=self._float(
                    record.get("secondary_voltage"), "DCNV.secondary_voltage", path
                ),
                transformer_power=self._float(
                    record.get("transformer_power"), "DCNV.transformer_power", path
                ),
                reactor_resistance=self._optional_float(
                    record.get("reactor_resistance")
                ),
                reactor_inductance=self._float(
                    record.get("reactor_inductance"), "DCNV.reactor_inductance", path
                ),
                ccc_capacitance=self._float(
                    record.get("ccc_capacitance"), "DCNV.ccc_capacitance", path
                ),
                frequency=self._float(record.get("frequency"), "DCNV.frequency", path),
                ext=self._source_ext("DCNV", record),
            )
            converter_stations[number] = station
            stations_by_dc_bus.setdefault(dc_bus_number, []).append(station)
            components.append(station)

        converter_controls: dict[int, ConverterControl] = {}
        for record in document.sections.get("DCCV", ()):
            number = self._integer(record.get("number"), "DCCV.number", path)
            if number in converter_controls:
                raise PWFParseError(f"{path}: duplicate DCCV control number {number}")
            if number not in converter_stations:
                raise PWFParseError(
                    f"{path}: DCCV.number references missing converter {number}"
                )
            steps_value = self._optional_float(record.get("transformer_tap_steps"))
            control = ConverterControl(
                name=f"converter-control-{number}",
                converter=converter_stations[number],
                slack=str(record.get("slack", "N")),
                inverter_control_mode=str(
                    record.get("inverter_control_mode", "")
                ).strip()
                or None,
                converter_control_type=str(
                    record.get("converter_control_type", "")
                ).strip(),
                specified_value=self._optional_float(record.get("specified_value")),
                current_margin=self._float(
                    record.get("current_margin"), "DCCV.current_margin", path
                ),
                max_overcurrent=self._float(
                    record.get("maximum_overcurrent"),
                    "DCCV.maximum_overcurrent",
                    path,
                ),
                converter_angle=self._float(
                    record.get("converter_angle"), "DCCV.converter_angle", path
                ),
                min_converter_angle=self._float(
                    record.get("minimum_converter_angle"),
                    "DCCV.minimum_converter_angle",
                    path,
                ),
                max_converter_angle=self._float(
                    record.get("maximum_converter_angle"),
                    "DCCV.maximum_converter_angle",
                    path,
                ),
                min_transformer_tap=self._optional_float(
                    record.get("minimum_transformer_tap")
                ),
                max_transformer_tap=self._optional_float(
                    record.get("maximum_transformer_tap")
                ),
                transformer_tap_steps=steps_value,
                power_control_min_dc_voltatge=self._float(
                    record.get("dc_voltage_minimum_for_power_control"),
                    "DCCV.dc_voltage_minimum_for_power_control",
                    path,
                ),
                tap_himvar_mode=str(record.get("tap_himvar_mode", "")).strip() or None,
                tap_reduced_voltage_mode=self._optional_float(
                    record.get("tap_reduced_voltage_mode")
                ),
                ext=self._source_ext("DCCV", record),
            )
            converter_controls[number] = control
            components.append(control)

        dc_lines = document.sections.get("DCLI", ())
        for record in dc_lines:
            from_number = self._integer(record.get("from_bus"), "DCLI.from_bus", path)
            to_number = self._integer(record.get("to_bus"), "DCLI.to_bus", path)
            if from_number not in dc_buses:
                raise PWFParseError(
                    f"{path}: DCLI.from_bus references missing DC bus {from_number}"
                )
            if to_number not in dc_buses:
                raise PWFParseError(
                    f"{path}: DCLI.to_bus references missing DC bus {to_number}"
                )
            from_bus = dc_buses[from_number]
            to_bus = dc_buses[to_number]
            rectifiers = [
                station
                for station in (
                    *stations_by_dc_bus.get(from_number, ()),
                    *stations_by_dc_bus.get(to_number, ()),
                )
                if station.mode == "R"
            ]
            inverters = [
                station
                for station in (
                    *stations_by_dc_bus.get(from_number, ()),
                    *stations_by_dc_bus.get(to_number, ()),
                )
                if station.mode == "I"
            ]
            if len(rectifiers) != 1 or len(inverters) != 1:
                raise PWFParseError(
                    f"{path}: DCLI {from_number}-{to_number} must resolve to "
                    "exactly one rectifier and one inverter converter"
                )
            link_numbers = {
                bus.dc_link_number for bus in (from_bus, to_bus) if bus.dc_link_number
            }
            if len(link_numbers) > 1:
                raise PWFParseError(
                    f"{path}: DCLI {from_number}-{to_number} connects "
                    "different DC links"
                )
            link_data = (
                dc_link_data.get(next(iter(link_numbers))) if link_numbers else None
            )
            circuit = str(record.get("dcli_circuit", "")).strip() or "1"
            rectifier = rectifiers[0]
            inverter = inverters[0]
            components.append(
                TwoTerminalLCCLine(
                    name=f"dc-line-{from_number}-{to_number}-{circuit}",
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=circuit,
                    available=link_data.available if link_data is not None else True,
                    resistance=self._float(
                        record.get("resistance"), "DCLI.resistance", path
                    ),
                    inductance=self._float(
                        record.get("inductance"), "DCLI.inductance", path
                    ),
                    capacity=self._float(record.get("capacity"), "DCLI.capacity", path),
                    line_data=link_data,
                    rectifier=rectifier,
                    inverter=inverter,
                    rectifier_control=converter_controls.get(rectifier.number),
                    inverter_control=converter_controls.get(inverter.number),
                    ext=self._source_ext("DCLI", record),
                )
            )

        self._deenergize_disconnected_buses(components)
        system = PowerFlowCase(name=document.title or path.stem)
        system.add_components(*components)
        return system

    @staticmethod
    def _negated(value: float | None) -> float | None:
        return None if value is None else -value

    @staticmethod
    def _deenergize_disconnected_buses(components: list[BaseComponent]) -> None:
        """Take out of service every AC component attached to a DBAR ``D`` bus."""
        off_buses = {
            id(component)
            for component in components
            if isinstance(component, ACBus) and not component.available
        }
        if not off_buses:
            return
        for component in components:
            if isinstance(component, ACBus) or not component.available:
                continue
            terminals = (
                getattr(component, name, None)
                for name in ("bus", "from_bus", "to_bus", "ac_bus")
            )
            if any(id(terminal) in off_buses for terminal in terminals):
                component.available = False

    @staticmethod
    def _key(value: Any) -> str:
        return "" if value is None else str(value).strip().upper()

    @staticmethod
    def _source_ext(section: str, record: _Record) -> dict[str, Any]:
        return {"source": "PWF", "section": section, "record": record}

    @staticmethod
    def _dger_generator_fields(record: _Record | None) -> dict[str, Any]:
        if record is None:
            return {}
        return {
            "participation_factor_percent": PWFParser._optional_float(
                record.get("participation_factor")
            ),
            "remote_control_participation_factor_percent": PWFParser._optional_float(
                record.get("remote_control_participation_factor")
            ),
            "nominal_power_factor": PWFParser._optional_float(
                record.get("nominal_power_factor")
            ),
            "armature_service_factor_percent": PWFParser._optional_float(
                record.get("armature_service_factor")
            ),
            "rotor_service_factor_percent": PWFParser._optional_float(
                record.get("rotor_service_factor")
            ),
            "load_angle_degrees": PWFParser._optional_float(record.get("load_angle")),
            "machine_reactance_percent": PWFParser._optional_float(
                record.get("machine_reactance")
            ),
            "nominal_apparent_power": PWFParser._optional_float(
                record.get("nominal_apparent_power")
            ),
        }

    @staticmethod
    def _dbsh_voltage(value: Any) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, str):
            stripped = value.strip()
            try:
                parsed = float(stripped.replace(",", "."))
            except ValueError:
                return None
            if "." not in stripped and "," not in stripped:
                parsed /= 1000.0
            return parsed
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    @staticmethod
    def _float(value: Any, field: str, path: Path) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PWFParseError(f"{path}: {field} must be numeric, got {value!r}")
        return float(value)

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip().replace(",", "."))
            except ValueError:
                return None
        return None

    @staticmethod
    def _scaled_optional_float(value: Any, factor: int) -> float | None:
        result = PWFParser._optional_float(value)
        return result * factor if result is not None else None

    @staticmethod
    def _per_unit_power(value: float | None, base_power_mva: float) -> float | None:
        return value / base_power_mva if value is not None else None

    @staticmethod
    def _power_base_mva(records: tuple[_Record, ...], path: Path) -> float:
        for record in reversed(records):
            if PWFParser._key(record.get("mnemonic")) == "BASE":
                value = PWFParser._float(record.get("value"), "DCTE.BASE", path)
                if value <= 0:
                    raise PWFParseError(f"{path}: DCTE.BASE must be greater than zero")
                return value
        return DEFAULT_POWER_BASE_MVA

    @staticmethod
    def _integer(value: Any, field: str, path: Path) -> int:
        if isinstance(value, bool):
            raise PWFParseError(f"{path}: {field} must be an integer, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                pass
        raise PWFParseError(f"{path}: {field} must be an integer, got {value!r}")

    @staticmethod
    def _bus_type(value: Any, path: Path) -> ACBusTypes:
        code = PWFParser._integer(value, "DBAR.type", path)
        try:
            return _PWF_BUS_TYPES[code]
        except KeyError as exc:
            raise PWFParseError(f"{path}: unsupported DBAR.type {code}") from exc

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                return None
        return None

    @staticmethod
    def _positive_int(value: Any, default: int) -> int:
        parsed = PWFParser._optional_int(value)
        return parsed if parsed is not None and parsed > 0 else default

    @staticmethod
    def _referenced_bus(
        value: Any, buses: Mapping[int, ACBus], field: str, path: Path
    ) -> ACBus:
        bus_number = PWFParser._integer(value, field, path)
        if bus_number not in buses:
            raise PWFParseError(f"{path}: {field} references missing bus {bus_number}")
        return buses[bus_number]

    @staticmethod
    def _transformer_reference_key(
        from_bus: ACBus, to_bus: ACBus, circuit: str
    ) -> tuple[int, int, str]:
        return (
            min(from_bus.number, to_bus.number),
            max(from_bus.number, to_bus.number),
            circuit,
        )

    @staticmethod
    def _controlled_bus_reference(
        value: Any,
        buses: Mapping[int, ACBus],
        from_bus: ACBus,
        field: str,
        path: Path,
    ) -> ACBus | None:
        if value is None or value == "":
            return None
        if isinstance(value, str) and value.strip().casefold() == "from bus":
            return from_bus

        bus_number = PWFParser._integer(value, field, path)
        if bus_number == 0:
            return None
        return PWFParser._referenced_bus(abs(bus_number), buses, field, path)


def parse_pwf(source: str | Path) -> PowerFlowCase:
    """Parse a PWF file into a ``PowerFlowCase``."""
    return PWFParser().parse(source)
