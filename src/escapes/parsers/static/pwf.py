"""Reader for fixed-width ANAREDE PWF files."""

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
    Generator,
    Line,
    Load,
    PowerFlowOption,
    ProgramConstant,
    Transformer2W,
)
from escapes.models.static.enums import OptionState
from escapes.system import PWFSystem

_Record = dict[str, Any]
_PWF_BUS_TYPES = {
    0: ACBusTypes.PQ,
    1: ACBusTypes.PV,
    2: ACBusTypes.REF,
    3: ACBusTypes.PQ,
}


class _BranchData(TypedDict):
    name: str
    from_bus: ACBus
    to_bus: ACBus
    circuit: str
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
    """Parse schema-driven PWF records into a ``PWFSystem``."""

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
        section_codes = set(field_order)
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

    def parse(self, source: str | Path) -> PWFSystem:
        """Read a PWF file and convert its AC network into a ``PWFSystem``."""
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
        areas = {
            self._key(record.get("area_number")): str(record.get("name", "")).strip()
            for record in document.sections.get("DARE", ())
        }

        buses: dict[int, ACBus] = {}
        for record in bus_records:
            number = self._integer(record.get("number"), "DBAR.number", path)
            if number in buses:
                raise PWFParseError(f"{path}: duplicate DBAR bus number {number}")
            base_group = self._key(record.get("voltage_base_group"))
            limit_group = self._key(record.get("voltage_limit_group"))
            limits = voltage_limits.get(limit_group, {})
            raw_name = str(record.get("name", "")).strip()
            buses[number] = ACBus(
                name=raw_name or f"Bus {number}",
                number=number,
                bus_type=self._bus_type(record.get("type"), path),
                area=self._integer(record.get("area"), "DBAR.area", path),
                voltage_pu=self._float(record.get("voltage"), "DBAR.voltage", path),
                angle_degrees=self._float(record.get("angle"), "DBAR.angle", path),
                base_voltage_kv=base_voltages.get(base_group),
                min_voltage_pu=self._optional_float(
                    limits.get("minimum_voltage_limit")
                ),
                max_voltage_pu=self._optional_float(
                    limits.get("maximum_voltage_limit")
                ),
                area_name=areas.get(self._key(record.get("area"))) or None,
                ext=self._source_ext("DBAR", record),
            )

        components: list[
            ACBus
            | Generator
            | Load
            | Line
            | Transformer2W
            | PowerFlowOption
            | ProgramConstant
        ] = list(buses.values())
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
                        ext=self._source_ext("DGEI", record),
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
            if not active and not reactive and not record.get("type"):
                continue
            components.append(
                Generator(
                    name=f"{buses[bus_number].name}-generator",
                    bus=buses[bus_number],
                    active_power=active / power_base_mva,
                    reactive_power=reactive / power_base_mva,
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
                    ext=self._source_ext("DBAR", record),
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
            phase_shift = self._float(
                record.get("phase_shift"), "DLIN.phase_shift", path
            )
            from_base = from_bus.base_voltage_kv
            to_base = to_bus.base_voltage_kv
            has_voltage_change = (
                from_base is not None
                and to_base is not None
                and not math.isclose(from_base, to_base, rel_tol=1e-6)
            )
            is_transformer = (
                has_voltage_change
                or not math.isclose(tap, 1.0, rel_tol=1e-6)
                or not math.isclose(phase_shift, 0.0, abs_tol=1e-9)
            )
            circuit = str(record.get("dlin_circuit", "")).strip() or "1"
            common: _BranchData = {
                "name": f"{from_bus.number}-{to_bus.number}-{circuit}",
                "from_bus": from_bus,
                "to_bus": to_bus,
                "circuit": circuit,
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
            if is_transformer:
                components.append(
                    Transformer2W(
                        **common,
                        tap_minimum_pu=self._optional_float(
                            record.get("tap_minimum")
                        ),
                        tap_maximum_pu=self._optional_float(
                            record.get("tap_maximum")
                        ),
                        tap_pu=tap,
                        phase_shift_degrees=phase_shift,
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
            else:
                components.append(Line(**common))

        system = PWFSystem(name=document.title or path.stem)
        system.add_components(*components)
        return system

    @staticmethod
    def _key(value: Any) -> str:
        return "" if value is None else str(value).strip().upper()

    @staticmethod
    def _source_ext(section: str, record: _Record) -> dict[str, Any]:
        return {"source": "PWF", "section": section, "record": record}

    @staticmethod
    def _float(value: Any, field: str, path: Path) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PWFParseError(f"{path}: {field} must be numeric, got {value!r}")
        return float(value)

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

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
        if isinstance(value, bool) or not isinstance(value, int):
            raise PWFParseError(f"{path}: {field} must be an integer, got {value!r}")
        return value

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
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    @staticmethod
    def _positive_int(value: Any, default: int) -> int:
        return value if isinstance(value, int) and value > 0 else default

    @staticmethod
    def _referenced_bus(
        value: Any, buses: Mapping[int, ACBus], field: str, path: Path
    ) -> ACBus:
        bus_number = PWFParser._integer(value, field, path)
        if bus_number not in buses:
            raise PWFParseError(f"{path}: {field} references missing bus {bus_number}")
        return buses[bus_number]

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


def parse_pwf(source: str | Path) -> PWFSystem:
    """Parse a PWF file into a ``PWFSystem``."""
    return PWFParser().parse(source)
