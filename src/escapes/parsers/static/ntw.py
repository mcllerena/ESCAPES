"""Reader for NTW files (Anarede & Organon)."""

from __future__ import annotations

import csv
import math
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Generator,
    Line,
    Load,
    ProgramConstant,
    Transformer2W,
)
from escapes.system import PowerFlowCase


class NTWParseError(ValueError):
    """Raised when an NTW record cannot be represented safely."""


@dataclass(frozen=True)
class _NTWRecord:
    section: str
    line_number: int
    values: tuple[str, ...]
    raw: str


class NTWParser:
    """Map core ANAREDE NTW records to ESCAPES static network models.

    Buses, constant-power loads, generators, transmission lines, and
    two-winding transformers are translated. Unsupported electrical equipment
    sections are rejected rather than silently omitted.
    """

    _section_pattern = re.compile(r"BEGIN\s+(.+?)\s+DATA\b", re.IGNORECASE)
    _number_pattern = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?$")
    _bus_types = {
        0: ACBusTypes.PQ,
        1: ACBusTypes.PV,
        2: ACBusTypes.PV,
        3: ACBusTypes.REF,
    }
    _unsupported_sections = (
        "SHUNT",
        "SERIES CAPACITOR",
        "DCLINK",
        "VSC",
        "IMPEDANCE CORRECTION",
        "LINE MUTUAL IMPEDANCE",
        "INDUCTION MOTOR",
        "BREAKER CONFIGURATION",
        "FACTS",
    )

    def parse(self, source: str | Path) -> PowerFlowCase:
        """Parse ``source`` into a per-unit ESCAPES power system."""
        path = Path(source)
        lines = path.read_bytes().decode("cp1252", errors="replace").splitlines()
        base_power_mva = self._read_base_power(lines, path)
        sections = self._read_sections(lines, path)
        self._reject_unsupported_sections(sections, path)

        areas = self._build_areas(sections.get("AREA", []), path)
        buses = self._build_buses(sections.get("BUS", []), areas, path)
        if not buses:
            raise NTWParseError(f"{path}: no bus records were found")
        buses_by_number = {bus.number: bus for bus in buses}

        components = [
            ProgramConstant(
                name="BASE",
                mnemonic="BASE",
                value=base_power_mva,
                description="NTW system MVA base",
                ext={
                    "source": "NTW",
                    "section": "HEADER",
                    "record": {
                        "line": 2,
                        "raw": lines[1],
                    },
                },
            ),
            *buses,
            *self._build_loads(
                sections.get("LOAD", []), buses_by_number, base_power_mva, path
            ),
            *self._build_generators(
                sections.get("GENERATOR", []), buses_by_number, base_power_mva, path
            ),
            *self._build_lines(
                sections.get("TRANSMISSION LINE", []),
                buses_by_number,
                base_power_mva,
                path,
            ),
            *self._build_transformers(
                sections.get("TRANSFORMER", []),
                buses_by_number,
                base_power_mva,
                path,
            ),
        ]
        system = PowerFlowCase(name=path.stem)
        system.add_components(*components)
        return system

    @classmethod
    def _read_base_power(cls, lines: list[str], path: Path) -> float:
        if len(lines) < 2:
            raise NTWParseError(f"{path}: NTW header is missing its base-power line")
        fields = lines[1].split()
        if len(fields) < 3:
            raise NTWParseError(
                f"{path}:2: expected date, time, and system base MVA in the header"
            )
        try:
            value = float(fields[-1].replace("D", "E").replace("d", "e"))
        except ValueError as exc:
            raise NTWParseError(
                f"{path}:2: invalid system base MVA {fields[-1]!r}"
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise NTWParseError(
                f"{path}:2: system base MVA must be positive and finite"
            )
        return value

    @classmethod
    def _read_sections(
        cls, lines: list[str], path: Path
    ) -> dict[str, list[_NTWRecord]]:
        sections: dict[str, list[_NTWRecord]] = {}
        section: str | None = None
        for line_number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("!"):
                continue
            match = cls._section_pattern.search(stripped)
            if match:
                section = cls._normalize_section(match.group(1))
                sections.setdefault(section, [])
                continue
            if section is None and not stripped.startswith("("):
                continue
            values = cls._tokens(line, path, line_number)
            if not values:
                continue
            if values[0].startswith("("):
                if section is None:
                    section = "BUS"
                    sections.setdefault(section, [])
                continue
            if section is None or re.match(r"^0\s*/", stripped):
                continue
            if values[0] == "0" and len(values) <= 2:
                continue
            if not cls._is_number(values[0]):
                raise NTWParseError(
                    f"{path}:{line_number}: unexpected non-record line in "
                    f"{section} section"
                )
            sections[section].append(
                _NTWRecord(section, line_number, tuple(values), line.rstrip())
            )
        return sections

    @staticmethod
    def _normalize_section(value: str) -> str:
        section = re.sub(r"\s+", " ", value.strip().upper()).removeprefix("OF ")
        return {"SWITCHED SHUNT": "SHUNT"}.get(section, section)

    @staticmethod
    def _tokens(line: str, path: Path, line_number: int) -> list[str]:
        try:
            record_line = line.rstrip().removesuffix("/").rstrip()
            if "," in line:
                values = next(
                    csv.reader(
                        [record_line],
                        delimiter=",",
                        quotechar="'",
                        skipinitialspace=True,
                        strict=True,
                    )
                )
            else:
                values = shlex.split(record_line, comments=False, posix=True)
        except (csv.Error, ValueError) as exc:
            raise NTWParseError(
                f"{path}:{line_number}: could not tokenize NTW record: {exc}"
            ) from exc
        return [
            value.strip().rstrip("/").strip().strip("'").strip() for value in values
        ]

    @classmethod
    def _is_number(cls, value: str) -> bool:
        return bool(cls._number_pattern.fullmatch(value.strip()))

    @classmethod
    def _reject_unsupported_sections(
        cls, sections: dict[str, list[_NTWRecord]], path: Path
    ) -> None:
        for section in cls._unsupported_sections:
            records = sections.get(section, [])
            if records:
                first = records[0]
                raise NTWParseError(
                    f"{path}:{first.line_number}: {section} records are not "
                    "supported by the current ESCAPES network models"
                )

    def _build_areas(self, records: list[_NTWRecord], path: Path) -> dict[int, str]:
        areas: dict[int, str] = {}
        seen_numbers: set[int] = set()
        for record in records:
            self._require_length(record, 4, path)
            number = self._integer(record, 0, "AREA.number", path)
            if number in seen_numbers:
                raise self._record_error(
                    record, path, "AREA.number", f"duplicate area {number}"
                )
            seen_numbers.add(number)
            name = record.values[3].strip()
            if self._is_placeholder_name(name):
                continue
            areas[number] = name
        return areas

    def _build_buses(
        self,
        records: list[_NTWRecord],
        areas: dict[int, str],
        path: Path,
    ) -> list[ACBus]:
        buses: list[ACBus] = []
        seen_numbers: set[int] = set()
        for record in records:
            self._require_length(record, 15, path)
            number = self._integer(record, 0, "BUS.BUS_ID", path)
            if number <= 0:
                raise self._record_error(
                    record, path, "BUS.BUS_ID", "must be a positive integer"
                )
            if number in seen_numbers:
                raise self._record_error(
                    record, path, "BUS.BUS_ID", f"duplicate bus {number}"
                )
            seen_numbers.add(number)

            type_code = self._integer(record, 3, "BUS.TP", path)
            try:
                bus_type = self._bus_types[type_code]
            except KeyError as exc:
                raise self._record_error(
                    record, path, "BUS.TP", f"unsupported bus type code {type_code}"
                ) from exc
            area_number = self._integer(record, 7, "BUS.ARE", path)
            base_voltage = self._float(record, 2, "BUS.VBASEKV", path)
            if base_voltage <= 0:
                raise self._record_error(
                    record, path, "BUS.VBASEKV", "must be positive"
                )
            shunt_status = self._status(record, 4, "BUS.S", path)
            shunt_g = self._float(record, 5, "BUS.GSHT_MW", path)
            shunt_b = self._float(record, 6, "BUS.BSHMVAR", path)
            if shunt_status and (shunt_g != 0.0 or shunt_b != 0.0):
                raise self._record_error(
                    record,
                    path,
                    "BUS.shunt",
                    "non-zero bus shunts are not supported by the current "
                    "network models",
                )

            buses.append(
                ACBus(
                    name=self._name(record, 1, f"Bus-{number}"),
                    number=number,
                    bus_type=bus_type,
                    area=area_number,
                    area_name=areas.get(area_number),
                    base_voltage_kv=base_voltage,
                    voltage_pu=self._float(record, 9, "BUS.MODV_PU", path),
                    angle_degrees=self._float(record, 10, "BUS.ANGV_DEG", path),
                    max_voltage_pu=self._float(record, 11, "BUS.VMXN_PU", path),
                    min_voltage_pu=self._float(record, 12, "BUS.VMNN_PU", path),
                    ext=self._source_ext(record),
                )
            )
        return buses

    def _build_loads(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        base_power_mva: float,
        path: Path,
    ) -> list[Load]:
        loads: list[Load] = []
        for record in records:
            self._require_length(record, 9, path)
            bus = self._referenced_bus(record, 0, "LOAD.BUS_ID", buses, path)
            status = self._status(record, 2, "LOAD.ST", path)
            active_power = sum(
                self._float(record, index, "LOAD.active_power", path)
                for index in (3, 5, 7)
            )
            reactive_power = sum(
                self._float(record, index, "LOAD.reactive_power", path)
                for index in (4, 6, 8)
            )
            identifier = record.values[1].strip() or "1"
            loads.append(
                Load(
                    name=self._name(record, 12, f"{bus.name}-load-{identifier}"),
                    bus=bus,
                    group=identifier,
                    active_power=active_power / base_power_mva,
                    reactive_power=reactive_power / base_power_mva,
                    base_power=base_power_mva,
                    active_power_base=base_power_mva,
                    reactive_power_base=base_power_mva,
                    available=bool(status),
                    units_in_operation=status,
                    ext=self._source_ext(record),
                )
            )
        return loads

    def _build_generators(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        base_power_mva: float,
        path: Path,
    ) -> list[Generator]:
        generators: list[Generator] = []
        for record in records:
            self._require_length(record, 18, path)
            bus = self._referenced_bus(record, 0, "GENERATOR.BUS_ID", buses, path)
            status = self._status(record, 12, "GENERATOR.ST", path)
            blocked = self._status(record, 17, "GENERATOR.BLOCKED", path)
            available = bool(status and not blocked)
            machine_base = self._float(record, 8, "GENERATOR.BASE_MVA", path)
            if machine_base <= 0:
                raise self._record_error(
                    record, path, "GENERATOR.BASE_MVA", "must be positive"
                )
            identifier = record.values[1].strip() or "1"
            generators.append(
                Generator(
                    name=self._name(record, 32, f"{bus.name}-generator-{identifier}"),
                    bus=bus,
                    base_power=machine_base,
                    active_power_base=base_power_mva,
                    reactive_power_base=base_power_mva,
                    active_power=(
                        self._float(record, 2, "GENERATOR.PG_MW", path) / base_power_mva
                    ),
                    reactive_power=(
                        self._float(record, 3, "GENERATOR.QG_MVAR", path)
                        / base_power_mva
                    ),
                    max_reactive_power=(
                        self._float(record, 4, "GENERATOR.QMX_MVAR", path)
                        / base_power_mva
                    ),
                    min_reactive_power=(
                        self._float(record, 5, "GENERATOR.QMN_MVAR", path)
                        / base_power_mva
                    ),
                    max_active_power=(
                        self._float(record, 14, "GENERATOR.PMAX_MW", path)
                        / base_power_mva
                    ),
                    min_active_power=(
                        self._float(record, 15, "GENERATOR.PMIN_MW", path)
                        / base_power_mva
                    ),
                    available=available,
                    units_in_operation=int(available),
                    ext=self._source_ext(record),
                )
            )
        return generators

    def _build_lines(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        base_power_mva: float,
        path: Path,
    ) -> list[Line]:
        lines: list[Line] = []
        for record in records:
            self._require_length(record, 11, path)
            from_bus = self._referenced_bus(
                record, 0, "TRANSMISSION LINE.BFR_ID", buses, path
            )
            to_bus = self._referenced_bus(
                record, 1, "TRANSMISSION LINE.BTO_ID", buses, path
            )
            from_status = self._status(record, 9, "TRANSMISSION LINE.F", path)
            to_status = self._status(record, 10, "TRANSMISSION LINE.T", path)
            circuit = record.values[2].strip() or "1"
            lines.append(
                Line(
                    name=self._name(
                        record,
                        17,
                        f"{from_bus.number}-{to_bus.number}-{circuit}",
                    ),
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=circuit,
                    resistance_pu=self._float(
                        record, 3, "TRANSMISSION LINE.RL_PU", path
                    ),
                    reactance_pu=self._float(
                        record, 4, "TRANSMISSION LINE.XL_PU", path
                    ),
                    susceptance=(
                        self._float(record, 5, "TRANSMISSION LINE.B_MVAR", path)
                        / base_power_mva
                    ),
                    base_power=base_power_mva,
                    susceptance_base=base_power_mva,
                    normal_capacity=self._capacity(
                        record, 6, "TRANSMISSION LINE.L1_MVA", base_power_mva, path
                    ),
                    emergency_capacity=self._capacity(
                        record, 7, "TRANSMISSION LINE.L2_MVA", base_power_mva, path
                    ),
                    available=bool(from_status and to_status),
                    ext=self._source_ext(record),
                )
            )
        return lines

    def _build_transformers(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        base_power_mva: float,
        path: Path,
    ) -> list[Transformer2W]:
        transformers: list[Transformer2W] = []
        for index, record in enumerate(records):
            if not self._is_transformer_header(record.values):
                continue
            self._require_length(record, 14, path)
            third_bus = self._integer(record, 2, "TRANSFORMER.BME_ID", path)
            winding_3_status = self._status(record, 8, "TRANSFORMER.ST3", path)
            if third_bus != 0 or winding_3_status:
                raise self._record_error(
                    record,
                    path,
                    "TRANSFORMER",
                    "three-winding transformers are not supported",
                )

            if index + 1 >= len(records):
                raise self._record_error(
                    record,
                    path,
                    "TRANSFORMER",
                    "missing winding continuation record",
                )
            continuation = records[index + 1]
            if self._is_transformer_header(continuation.values):
                raise self._record_error(
                    record,
                    path,
                    "TRANSFORMER",
                    "missing winding continuation record",
                )
            self._require_length(continuation, 8, path)

            from_bus = self._referenced_bus(
                record, 0, "TRANSFORMER.BFR_ID", buses, path
            )
            to_bus = self._referenced_bus(record, 1, "TRANSFORMER.BTO_ID", buses, path)
            winding_1_status = self._status(record, 6, "TRANSFORMER.ST1", path)
            winding_2_status = self._status(record, 7, "TRANSFORMER.ST2", path)
            magnetizing_g = self._float(
                record, 4, "TRANSFORMER.magnetizing_conductance", path
            )
            magnetizing_b = self._float(
                record, 5, "TRANSFORMER.magnetizing_susceptance", path
            )
            if (
                winding_1_status
                and winding_2_status
                and (magnetizing_g != 0.0 or magnetizing_b != 0.0)
            ):
                raise self._record_error(
                    record,
                    path,
                    "TRANSFORMER.magnetizing_admittance",
                    "non-zero magnetizing admittance is not supported",
                )

            tap = self._float(continuation, 3, "TRANSFORMER.TAP_PU", path)
            if tap <= 0:
                raise self._record_error(
                    continuation, path, "TRANSFORMER.TAP_PU", "must be positive"
                )
            circuit = record.values[3].strip() or "1"
            ext = self._source_ext(record)
            ext["continuation"] = self._source_ext(continuation)["record"]
            transformers.append(
                Transformer2W(
                    name=f"{from_bus.number}-{to_bus.number}-{circuit}",
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=circuit,
                    resistance_pu=self._float(
                        continuation, 1, "TRANSFORMER.R_PU", path
                    ),
                    reactance_pu=self._float(continuation, 2, "TRANSFORMER.X_PU", path),
                    tap_pu=tap,
                    phase_shift_degrees=self._float(
                        continuation, 4, "TRANSFORMER.PHASE_SHIFT_DEG", path
                    ),
                    base_power=base_power_mva,
                    susceptance_base=base_power_mva,
                    normal_capacity=self._capacity(
                        continuation, 5, "TRANSFORMER.RATE_A_MVA", base_power_mva, path
                    ),
                    emergency_capacity=self._capacity(
                        continuation, 6, "TRANSFORMER.RATE_B_MVA", base_power_mva, path
                    ),
                    available=bool(winding_1_status and winding_2_status),
                    ext=ext,
                )
            )
        return transformers

    @staticmethod
    def _is_transformer_header(values: tuple[str, ...]) -> bool:
        return len(values) >= 14 and not (
            len(values) > 14 and NTWParser._is_number(values[14])
        )

    def _referenced_bus(
        self,
        record: _NTWRecord,
        index: int,
        field: str,
        buses: dict[int, ACBus],
        path: Path,
    ) -> ACBus:
        number = self._integer(record, index, field, path)
        try:
            return buses[number]
        except KeyError as exc:
            raise self._record_error(
                record, path, field, f"references missing bus {number}"
            ) from exc

    def _capacity(
        self,
        record: _NTWRecord,
        index: int,
        field: str,
        base_power_mva: float,
        path: Path,
    ) -> float | None:
        value = self._float(record, index, field, path)
        if value < 0:
            raise self._record_error(record, path, field, "cannot be negative")
        return value / base_power_mva if value > 0 else None

    def _status(self, record: _NTWRecord, index: int, field: str, path: Path) -> int:
        value = self._integer(record, index, field, path)
        if value not in (0, 1):
            raise self._record_error(record, path, field, "must be 0 or 1")
        return value

    def _integer(self, record: _NTWRecord, index: int, field: str, path: Path) -> int:
        value = self._float(record, index, field, path)
        if value != int(value):
            raise self._record_error(
                record, path, field, f"must be an integer, got {record.values[index]!r}"
            )
        return int(value)

    def _float(self, record: _NTWRecord, index: int, field: str, path: Path) -> float:
        self._require_length(record, index + 1, path, field)
        raw = record.values[index]
        try:
            value = float(raw.replace("D", "E").replace("d", "e"))
        except ValueError as exc:
            raise self._record_error(
                record, path, field, f"invalid number {raw!r}"
            ) from exc
        if not math.isfinite(value):
            raise self._record_error(
                record, path, field, f"must be finite, got {raw!r}"
            )
        return value

    @staticmethod
    def _require_length(
        record: _NTWRecord,
        length: int,
        path: Path,
        field: str | None = None,
    ) -> None:
        if len(record.values) < length:
            description = field or f"{record.section} record"
            raise NTWParseError(
                f"{path}:{record.line_number}: {description} requires at least "
                f"{length} fields, found {len(record.values)}"
            )

    @staticmethod
    def _record_error(
        record: _NTWRecord, path: Path, field: str, message: str
    ) -> NTWParseError:
        return NTWParseError(f"{path}:{record.line_number}: {field}: {message}")

    @staticmethod
    def _name(record: _NTWRecord, index: int, fallback: str) -> str:
        if index < len(record.values):
            value = record.values[index].strip()
            if not NTWParser._is_placeholder_name(value):
                return value
        return fallback

    @staticmethod
    def _is_placeholder_name(value: str) -> bool:
        if not value or value.casefold() in {"none", "null", "unnamed"}:
            return True
        try:
            return float(value) == 0.0
        except ValueError:
            return False

    @staticmethod
    def _source_ext(record: _NTWRecord) -> dict[str, object]:
        return {
            "source": "NTW",
            "section": record.section,
            "record": {
                "line": record.line_number,
                "raw": record.raw,
                "values": list(record.values),
            },
        }


def parse_ntw(source: str | Path) -> PowerFlowCase:
    """Parse an ANAREDE NTW file into an ESCAPES power system."""
    return NTWParser().parse(source)
