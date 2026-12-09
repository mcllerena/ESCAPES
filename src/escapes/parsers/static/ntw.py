"""Parser for NTW (network) files."""

from __future__ import annotations

import csv
import math
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from escapes.models.static import (
    ACBus,
    ACBusTypes,
    Area,
    AreaInterchange,
    BusShuntBank,
    FACTSDevices,
    Generator,
    Line,
    LineMutualImpedance,
    LineShuntBank,
    Load,
    LTCTransformer,
    NTWConverterTerminalData,
    NTWDCLinkData,
    PhaseShiftingTransformer,
    ProgramConstant,
    SeriesCapacitor,
    SwitchedShunt,
    Transformer2W,
    TwoTerminalLCCLine,
)
from escapes.models.static.attributes import GeographicInfo
from escapes.models.static.named_tuples import GeoLocation
from escapes.parsers.static._branch_utils import (
    exceeds_ltc_voltage_difference_threshold,
)
from escapes.system import PowerFlowCase


class _TransformerData(TypedDict):
    name: str
    from_bus: ACBus
    to_bus: ACBus
    circuit: str
    resistance_pu: float
    reactance_pu: float
    tap_pu: float
    base_power: float
    susceptance_base: float
    normal_capacity: float | None
    emergency_capacity: float | None
    available: bool
    ext: dict[str, Any]


class _LineData(TypedDict):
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
    available: bool
    ext: dict[str, Any]


class NTWParseError(ValueError):
    """Raised when an NTW record cannot be represented safely."""


@dataclass(frozen=True)
class _NTWRecord:
    section: str
    line_number: int
    values: tuple[str, ...]
    raw: str


class NTWParser:
    """Map core NTW records to ESCAPES static network models.

    Core network records, area settings, NTW FACTS devices, series capacitors,
    DC links, and line mutual impedances are translated. Unsupported electrical
    equipment sections are rejected rather than silently omitted.
    """

    _section_pattern = re.compile(r"BEGIN\s+(.+?)\s+DATA\b", re.IGNORECASE)
    _number_pattern = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?$")
    _bus_types = {
        0: ACBusTypes.PQ,
        1: ACBusTypes.PV,
        2: ACBusTypes.PV,
        3: ACBusTypes.REF,
        4: ACBusTypes.ISOLATED,
    }
    _unsupported_sections = (
        "VSC",
        "IMPEDANCE CORRECTION",
        "INDUCTION MOTOR",
        "BREAKER CONFIGURATION",
    )

    def parse(self, source: str | Path) -> PowerFlowCase:
        """Parse ``source`` into a per-unit ESCAPES power system."""
        path = Path(source)
        lines = path.read_bytes().decode("cp1252", errors="replace").splitlines()
        base_power_mva = self._read_base_power(lines, path)
        sections = self._read_sections(lines, path)
        self._reject_unsupported_sections(sections, path)

        areas = self._build_areas(sections.get("AREA", []), path)
        substation_locations = self._build_substation_locations(
            sections.get("SUBSTATION", []), path
        )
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
            *areas.values(),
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
            *self._build_facts_devices(
                sections.get("FACTS", []), buses_by_number, path
            ),
            *self._build_area_interchanges(sections.get("AREA", []), areas, path),
            *self._build_shunts(sections.get("SHUNT", []), buses_by_number, path),
            *self._build_series_capacitors(
                sections.get("SERIES CAPACITOR", []),
                buses_by_number,
                base_power_mva,
                path,
            ),
            *self._build_dc_links(sections.get("DCLINK", []), buses_by_number, path),
            *self._build_line_mutual_impedances(
                sections.get("LINE MUTUAL IMPEDANCE", []), buses_by_number, path
            ),
        ]
        system = PowerFlowCase(name=path.stem)
        system.add_components(*components)
        self._attach_substation_geographic_info(
            system, buses, substation_locations, path
        )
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
            if section != "FACTS" and not cls._is_number(values[0]):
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

    def _build_areas(self, records: list[_NTWRecord], path: Path) -> dict[int, Area]:
        areas: dict[int, Area] = {}
        seen_numbers: set[int] = set()
        for record in records:
            self._require_length(record, 4, path)
            number = self._integer(record, 0, "AREA.number", path)
            if number <= 0:
                raise self._record_error(
                    record, path, "AREA.number", "must be a positive integer"
                )
            if number in seen_numbers:
                raise self._record_error(
                    record, path, "AREA.number", f"duplicate area {number}"
                )
            seen_numbers.add(number)
            areas[number] = Area(
                name=self._name(record, 3, f"Area {number}"),
                number=number,
                area_switch_id=self._integer(record, 1, "AREA.ASW_ID", path),
                ext=self._source_ext(record),
            )
        return areas

    def _build_area_interchanges(
        self,
        records: list[_NTWRecord],
        areas: dict[int, Area],
        path: Path,
    ) -> list[AreaInterchange]:
        interchanges: list[AreaInterchange] = []
        for record in records:
            area_number = self._integer(record, 0, "AREA.number", path)
            try:
                area = areas[area_number]
            except KeyError as exc:
                raise self._record_error(
                    record, path, "AREA.number", f"area {area_number} was not built"
                ) from exc
            interchanges.append(
                AreaInterchange(
                    name=f"area-interchange-{area_number}",
                    area=area,
                    net_interchange=self._float(record, 2, "AREA.INT_MW", path),
                    ext=self._source_ext(record),
                )
            )
        return interchanges

    def _build_substation_locations(
        self, records: list[_NTWRecord], path: Path
    ) -> dict[int, tuple[float, float]]:
        locations: dict[int, tuple[float, float]] = {}
        for record in records:
            self._require_length(record, 4, path)
            number = self._integer(record, 0, "SUBSTATION.NUM", path)
            if number <= 0:
                raise self._record_error(
                    record, path, "SUBSTATION.NUM", "must be a positive integer"
                )
            if number in locations:
                raise self._record_error(
                    record, path, "SUBSTATION.NUM", f"duplicate substation {number}"
                )
            latitude = self._float(record, 2, "SUBSTATION.LATITUDE", path)
            longitude = self._float(record, 3, "SUBSTATION.LONGITUDE", path)
            if not -90.0 <= latitude <= 90.0:
                raise self._record_error(
                    record, path, "SUBSTATION.LATITUDE", "must be between -90 and 90"
                )
            if not -180.0 <= longitude <= 180.0:
                raise self._record_error(
                    record,
                    path,
                    "SUBSTATION.LONGITUDE",
                    "must be between -180 and 180",
                )
            locations[number] = (latitude, longitude)
        return locations

    @staticmethod
    def _attach_substation_geographic_info(
        system: PowerFlowCase,
        buses: list[ACBus],
        locations: dict[int, tuple[float, float]],
        path: Path,
    ) -> None:
        if not locations:
            return
        for bus in buses:
            number = bus.substation_number
            if number in (None, 0):
                continue
            try:
                latitude, longitude = locations[number]
            except KeyError as exc:
                raise NTWParseError(
                    f"{path}: BUS {bus.number}: SUBSTATION references missing "
                    f"substation {number}"
                ) from exc
            system.add_supplemental_attribute(
                bus,
                GeographicInfo(
                    geo_json=GeoLocation(
                        coordinates=[longitude, latitude], type="Point"
                    )
                ),
            )

    def _build_buses(
        self,
        records: list[_NTWRecord],
        areas: dict[int, Area],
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
            area = areas.get(area_number)
            if areas and area_number != 0 and area is None:
                raise self._record_error(
                    record,
                    path,
                    "BUS.ARE",
                    f"references missing area {area_number}",
                )
            base_voltage = self._float(record, 2, "BUS.VBASEKV", path)
            if base_voltage <= 0:
                raise self._record_error(
                    record, path, "BUS.VBASEKV", "must be positive"
                )
            shunt_status = self._status(record, 4, "BUS.S", path)
            shunt_g = self._float(record, 5, "BUS.GSHT_MW", path)
            shunt_b = self._float(record, 6, "BUS.BSHMVAR", path)

            buses.append(
                ACBus(
                    name=self._name(record, 1, f"Bus-{number}"),
                    number=number,
                    bus_type=bus_type,
                    area=area_number,
                    area_name=area.name if area is not None else None,
                    area_component=area,
                    base_voltage_kv=base_voltage,
                    voltage_pu=self._float(record, 9, "BUS.MODV_PU", path),
                    angle_degrees=self._float(record, 10, "BUS.ANGV_DEG", path),
                    max_voltage_pu=self._float(record, 11, "BUS.VMXN_PU", path),
                    min_voltage_pu=self._float(record, 12, "BUS.VMNN_PU", path),
                    shunt_status=bool(shunt_status),
                    shunt_conductance=shunt_g,
                    shunt_susceptance=shunt_b,
                    substation_number=(
                        self._integer(record, 16, "BUS.SUBSTATION", path)
                        if len(record.values) > 16
                        else None
                    ),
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
    ) -> list[Line | LTCTransformer | SwitchedShunt | LineShuntBank]:
        lines: list[Line | LTCTransformer | SwitchedShunt | LineShuntBank] = []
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
            line_data: _LineData = {
                "name": self._name(
                    record,
                    17,
                    f"{from_bus.number}-{to_bus.number}-{circuit}",
                ),
                "from_bus": from_bus,
                "to_bus": to_bus,
                "circuit": circuit,
                "resistance_pu": self._float(
                    record, 3, "TRANSMISSION LINE.RL_PU", path
                ),
                "reactance_pu": self._float(record, 4, "TRANSMISSION LINE.XL_PU", path),
                "susceptance": (
                    self._float(record, 5, "TRANSMISSION LINE.B_MVAR", path)
                    / base_power_mva
                ),
                "base_power": base_power_mva,
                "susceptance_base": base_power_mva,
                "normal_capacity": self._capacity(
                    record, 6, "TRANSMISSION LINE.L1_MVA", base_power_mva, path
                ),
                "emergency_capacity": self._capacity(
                    record, 7, "TRANSMISSION LINE.L2_MVA", base_power_mva, path
                ),
                "available": bool(from_status and to_status),
                "ext": self._source_ext(record),
            }
            if exceeds_ltc_voltage_difference_threshold(from_bus, to_bus):
                lines.append(LTCTransformer(**line_data))
            else:
                lines.append(Line(**line_data))
            lines.extend(
                self._build_line_terminal_shunts(
                    record, from_bus, to_bus, circuit, base_power_mva, path
                )
            )
        return lines

    def _build_line_terminal_shunts(
        self,
        record: _NTWRecord,
        from_bus: ACBus,
        to_bus: ACBus,
        circuit: str,
        base_power_mva: float,
        path: Path,
    ) -> list[SwitchedShunt | LineShuntBank]:
        """Build line reactors from the SHTF1/SHTT1 ... SHTF3/SHTT3 fields.

        Each bank is a ``(status, G, B)`` triple in system-base p.u.; banks
        alternate between the from and to terminals.
        """
        components: list[SwitchedShunt | LineShuntBank] = []
        for bank_index, offset in enumerate(range(22, 40, 3)):
            if len(record.values) < offset + 3:
                break
            side, terminal = (
                ("from", from_bus) if bank_index % 2 == 0 else ("to", to_bus)
            )
            number = bank_index // 2 + 1
            field = f"TRANSMISSION LINE.BSHT{side[0].upper()}{number}_PU"
            status = self._status(record, offset, field, path)
            conductance = self._float(record, offset + 1, field, path)
            susceptance = self._float(record, offset + 2, field, path)
            if not status or susceptance == 0.0:
                continue
            if conductance != 0.0:
                raise self._record_error(
                    record, path, field, "line-shunt conductance is not supported"
                )
            name = (
                f"line-shunt-{from_bus.number}-{to_bus.number}-{circuit}-{side}{number}"
            )
            bank = LineShuntBank(
                name=f"{name}-bank",
                bank_number=number,
                reactive_power_per_unit=susceptance * base_power_mva,
                ext=self._source_ext(record),
            )
            components.extend(
                (
                    bank,
                    SwitchedShunt(
                        name=name,
                        from_bus=from_bus,
                        to_bus=to_bus,
                        circuit=circuit,
                        control_mode="F",
                        initial_reactive_injection=susceptance * base_power_mva,
                        extremity_bus=terminal,
                        banks=[bank],
                        ext=self._source_ext(record),
                    ),
                )
            )
        return components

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
            phase_shift = self._float(
                continuation, 4, "TRANSFORMER.PHASE_SHIFT_DEG", path
            )
            transformer_data: _TransformerData = {
                "name": f"{from_bus.number}-{to_bus.number}-{circuit}",
                "from_bus": from_bus,
                "to_bus": to_bus,
                "circuit": circuit,
                "resistance_pu": self._float(continuation, 1, "TRANSFORMER.R_PU", path),
                "reactance_pu": self._float(continuation, 2, "TRANSFORMER.X_PU", path),
                "tap_pu": tap,
                "base_power": base_power_mva,
                "susceptance_base": base_power_mva,
                "normal_capacity": self._capacity(
                    continuation, 5, "TRANSFORMER.RATE_A_MVA", base_power_mva, path
                ),
                "emergency_capacity": self._capacity(
                    continuation, 6, "TRANSFORMER.RATE_B_MVA", base_power_mva, path
                ),
                "available": bool(winding_1_status and winding_2_status),
                "ext": ext,
            }
            if math.isclose(phase_shift, 0.0, abs_tol=1e-9):
                transformer_type = (
                    LTCTransformer
                    if exceeds_ltc_voltage_difference_threshold(from_bus, to_bus)
                    else Transformer2W
                )
                transformers.append(transformer_type(**transformer_data))
            else:
                transformers.append(
                    PhaseShiftingTransformer(
                        **transformer_data,
                        phase_shift_degrees=phase_shift,
                    )
                )
        return transformers

    def _build_facts_devices(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        path: Path,
    ) -> list[FACTSDevices]:
        devices: list[FACTSDevices] = []
        expected_fields = 26
        for record in records:
            if len(record.values) != expected_fields:
                raise self._record_error(
                    record,
                    path,
                    "FACTS.record",
                    f"expected {expected_fields} fields, found {len(record.values)}",
                )
            devices.append(
                FACTSDevices(
                    name=self._name(record, 0, f"FACTS-{record.line_number}"),
                    send_bus=self._referenced_bus(
                        record, 1, "FACTS.SEND_BUS", buses, path
                    ),
                    terminal_bus=self._referenced_bus(
                        record, 2, "FACTS.TERMINAL_BUS", buses, path
                    ),
                    crc=self._integer(record, 3, "FACTS.CRC", path),
                    device_type=self._integer(record, 4, "FACTS.TYPE", path),
                    pref_mw=self._float(record, 5, "FACTS.PREF_MW", path),
                    qref_mvar=self._float(record, 6, "FACTS.QREF_MVAR", path),
                    vset_pu=self._float(record, 7, "FACTS.VSET_PU", path),
                    ishtmax_mva=self._float(record, 8, "FACTS.ISHTMAX_MVA", path),
                    ptrxmax_mw=self._float(record, 9, "FACTS.PTRXMAX_MW", path),
                    vtmin_pu=self._float(record, 10, "FACTS.VTMIN_PU", path),
                    vtmax_pu=self._float(record, 11, "FACTS.VTMAX_PU", path),
                    vcmax_pu=self._float(record, 12, "FACTS.VCMAX_PU", path),
                    vcmin_pu=self._float(record, 13, "FACTS.VCMIN_PU", path),
                    icmax_mva=self._float(record, 14, "FACTS.ICMAX_MVA", path),
                    icemr_mva=self._float(record, 15, "FACTS.ICEMR_MVA", path),
                    icmin_mva=self._float(record, 16, "FACTS.ICMIN_MVA", path),
                    xc_pu=self._float(record, 17, "FACTS.XC_PU", path),
                    droop=self._float(record, 18, "FACTS.DROOP", path),
                    curovr=self._float(record, 19, "FACTS.CUROVR", path),
                    iini=self._float(record, 20, "FACTS.IINI", path),
                    iinc=self._float(record, 21, "FACTS.IINC", path),
                    ioffi=self._float(record, 22, "FACTS.IOFFI", path),
                    ioffc=self._float(record, 23, "FACTS.IOFFC", path),
                    status=self._integer(record, 24, "FACTS.STATUS", path),
                    owner=self._integer(record, 25, "FACTS.OWNER", path),
                    ext=self._source_ext(record),
                )
            )
        return devices

    def _build_shunts(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        path: Path,
    ) -> list[SwitchedShunt | BusShuntBank]:
        components: list[SwitchedShunt | BusShuntBank] = []
        for record in records:
            if len(record.values) < 11 or (len(record.values) - 7) % 4:
                raise self._record_error(
                    record,
                    path,
                    "SHUNT",
                    "expected seven controller fields followed by four fields per bank",
                )
            bus = self._referenced_bus(record, 0, "SHUNT.BUS_ID", buses, path)
            control_bus_number = self._integer(record, 4, "SHUNT.BCO_ID", path)
            controlled_bus = (
                buses.get(control_bus_number) if control_bus_number else None
            )
            if control_bus_number and controlled_bus is None:
                raise self._record_error(
                    record,
                    path,
                    "SHUNT.BCO_ID",
                    f"references missing bus {control_bus_number}",
                )
            status = self._status(record, 6, "SHUNT.ST", path)
            name = f"ntw-switched-shunt-{bus.number}-{record.line_number}"
            banks: list[BusShuntBank] = []
            bank_count = (len(record.values) - 7) // 4
            for bank_index in range(bank_count):
                offset = 7 + bank_index * 4
                bank_status = self._status(
                    record, offset, f"SHUNT.ST{bank_index + 1}", path
                )
                banks.append(
                    BusShuntBank(
                        name=f"{name}-bank-{bank_index + 1}",
                        bank_number=bank_index + 1,
                        state="L" if bank_status else "D",
                        available=bool(bank_status),
                        total_units=self._integer(
                            record, offset + 1, f"SHUNT.N{bank_index + 1}", path
                        ),
                        units_in_operation=None,
                        reactive_power_per_unit=self._float(
                            record,
                            offset + 2,
                            f"SHUNT.B{bank_index + 1}_MVAR",
                            path,
                        ),
                        zero_sequence_impedance_pu=self._float(
                            record,
                            offset + 3,
                            f"SHUNT.XZ{bank_index + 1}_PU",
                            path,
                        ),
                        ext={
                            "source": "NTW",
                            "section": "SHUNT",
                            "record": {
                                "line": record.line_number,
                                "raw": record.raw,
                                "stage": bank_index + 1,
                            },
                        },
                    )
                )

            components.extend(banks)
            components.append(
                SwitchedShunt(
                    name=name,
                    from_bus=bus,
                    control_mode=str(self._integer(record, 1, "SHUNT.TC", path)),
                    max_voltage=self._float(record, 2, "SHUNT.VMAX_PU", path),
                    min_voltage=self._float(record, 3, "SHUNT.VMIN_PU", path),
                    controlled_bus=controlled_bus,
                    initial_reactive_injection=self._float(
                        record, 5, "SHUNT.B0_MVAR", path
                    ),
                    banks=banks,
                    available=bool(status),
                    ext=self._source_ext(record),
                )
            )
        return components

    def _build_series_capacitors(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        base_power_mva: float,
        path: Path,
    ) -> list[SeriesCapacitor]:
        capacitors: list[SeriesCapacitor] = []
        for record in records:
            self._require_length(record, 18, path)
            from_bus = self._referenced_bus(
                record, 0, "SERIES CAPACITOR.BFROM_ID", buses, path
            )
            to_bus = self._referenced_bus(
                record, 1, "SERIES CAPACITOR.BTO_ID", buses, path
            )
            from_breaker_status = self._status(
                record, 14, "SERIES CAPACITOR.BRKERF_ST", path
            )
            to_breaker_status = self._status(
                record, 15, "SERIES CAPACITOR.BRKERT_ST", path
            )
            capacitors.append(
                SeriesCapacitor(
                    name=self._name(
                        record, 17, f"{from_bus.number}-{to_bus.number}-capacitor"
                    ),
                    from_bus=from_bus,
                    to_bus=to_bus,
                    circuit=record.values[2].strip() or "1",
                    resistance_pu=self._float(record, 3, "SERIES CAPACITOR.R_PU", path),
                    reactance_pu=self._float(record, 4, "SERIES CAPACITOR.X_PU", path),
                    base_power=base_power_mva,
                    susceptance_base=base_power_mva,
                    normal_capacity=self._capacity(
                        record, 5, "SERIES CAPACITOR.RATEA_MVA", base_power_mva, path
                    ),
                    emergency_capacity=self._capacity(
                        record, 6, "SERIES CAPACITOR.RATEB_MVA", base_power_mva, path
                    ),
                    short_term_capacity=self._capacity(
                        record, 7, "SERIES CAPACITOR.RATEC_MVA", base_power_mva, path
                    ),
                    from_shunt_status=self._status(
                        record, 8, "SERIES CAPACITOR.SHTF_ST", path
                    ),
                    from_shunt_conductance=self._float(
                        record, 9, "SERIES CAPACITOR.GSHTF", path
                    ),
                    from_shunt_susceptance=self._float(
                        record, 10, "SERIES CAPACITOR.BSHTF", path
                    ),
                    to_shunt_status=self._status(
                        record, 11, "SERIES CAPACITOR.SHTT_ST", path
                    ),
                    to_shunt_conductance=self._float(
                        record, 12, "SERIES CAPACITOR.GSHTT", path
                    ),
                    to_shunt_susceptance=self._float(
                        record, 13, "SERIES CAPACITOR.BSHTT", path
                    ),
                    from_breaker_status=from_breaker_status,
                    to_breaker_status=to_breaker_status,
                    owner=self._integer(record, 16, "SERIES CAPACITOR.OWNER", path),
                    available=bool(from_breaker_status and to_breaker_status),
                    ext=self._source_ext(record),
                )
            )
        return capacitors

    def _build_dc_links(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        path: Path,
    ) -> list[TwoTerminalLCCLine]:
        if len(records) % 3:
            record = records[-1]
            raise self._record_error(
                record,
                path,
                "DCLINK",
                "expected one link header followed by rectifier and inverter records",
            )

        lines: list[TwoTerminalLCCLine] = []
        for index in range(0, len(records), 3):
            header, rectifier_record, inverter_record = records[index : index + 3]
            for record in (header, rectifier_record, inverter_record):
                self._require_length(record, 13, path)

            status = self._status(header, 9, "DCLINK.STATUS", path)
            rectifier = self._build_ntw_converter_terminal(
                rectifier_record, "DCLINK.RET", buses, path
            )
            inverter = self._build_ntw_converter_terminal(
                inverter_record, "DCLINK.INV", buses, path
            )
            pole_id = header.values[0].strip()
            name = (
                f"{rectifier.ac_bus.number}-{inverter.ac_bus.number}"
                f"#{pole_id or index // 3 + 1}"
            )
            ext = self._source_ext(header)
            ext["rectifier_record"] = self._source_ext(rectifier_record)["record"]
            ext["inverter_record"] = self._source_ext(inverter_record)["record"]
            lines.append(
                TwoTerminalLCCLine(
                    name=name,
                    circuit=pole_id or "1",
                    resistance=self._float(header, 4, "DCLINK.RL_OHM", path),
                    capacity=self._float(header, 11, "DCLINK.PNOM_MW", path),
                    available=bool(status),
                    ntw_dclink=NTWDCLinkData(
                        area_number=self._integer(header, 1, "DCLINK.ARE", path),
                        zone_number=self._integer(header, 2, "DCLINK.ZON", path),
                        control_type=self._integer(header, 3, "DCLINK.TC", path),
                        control_set_value=self._float(
                            header, 5, "DCLINK.VALCONT", path
                        ),
                        voltage_setpoint_kv=self._float(
                            header, 6, "DCLINK.VSPEC_KV", path
                        ),
                        min_commutation_voltage_kv=self._float(
                            header, 7, "DCLINK.VCCMIN_KV", path
                        ),
                        current_margin_a=self._float(header, 8, "DCLINK.DELTI_A", path),
                        nominal_voltage_kv=self._float(
                            header, 10, "DCLINK.VNOM_KV", path
                        ),
                        pole_name=self._name(header, 12, name),
                        rectifier=rectifier,
                        inverter=inverter,
                    ),
                    ext=ext,
                )
            )
        return lines

    def _build_ntw_converter_terminal(
        self,
        record: _NTWRecord,
        field_prefix: str,
        buses: dict[int, ACBus],
        path: Path,
    ) -> NTWConverterTerminalData:
        return NTWConverterTerminalData(
            ac_bus=self._referenced_bus(
                record, 0, f"{field_prefix}.BUS_ID", buses, path
            ),
            number_of_converters=self._integer(record, 1, f"{field_prefix}.NC", path),
            converter_angle_degrees=self._float(
                record, 2, f"{field_prefix}.ALFA", path
            ),
            min_converter_angle_degrees=self._float(
                record, 3, f"{field_prefix}.ALFMN", path
            ),
            transformer_resistance_pu=self._float(
                record, 4, f"{field_prefix}.RTRFC_PU", path
            ),
            transformer_reactance_ohm=self._float(
                record, 5, f"{field_prefix}.XTRFC_PU", path
            ),
            base_voltage_kv=self._float(record, 6, f"{field_prefix}.BASE_KV", path),
            transformer_ratio=self._float(record, 7, f"{field_prefix}.TRR", path),
            tap_pu=self._float(record, 8, f"{field_prefix}.TAPC_PU", path),
            max_tap_pu=self._float(record, 9, f"{field_prefix}.TMXC_PU", path),
            min_tap_pu=self._float(record, 10, f"{field_prefix}.TMNC_PU", path),
            tap_step_pu=self._float(record, 11, f"{field_prefix}.TSTC_PU", path),
            commutation_capacitor_reactance_ohm=self._float(
                record, 12, f"{field_prefix}.XCCC_OHM", path
            ),
        )

    def _build_line_mutual_impedances(
        self,
        records: list[_NTWRecord],
        buses: dict[int, ACBus],
        path: Path,
    ) -> list[LineMutualImpedance]:
        impedances: list[LineMutualImpedance] = []
        for record in records:
            self._require_length(record, 12, path)
            line_1_from_bus = self._referenced_bus(
                record, 0, "LINE MUTUAL IMPEDANCE.BFR1", buses, path
            )
            line_1_to_bus = self._referenced_bus(
                record, 1, "LINE MUTUAL IMPEDANCE.BTO1", buses, path
            )
            line_2_from_bus = self._referenced_bus(
                record, 5, "LINE MUTUAL IMPEDANCE.BFR2", buses, path
            )
            line_2_to_bus = self._referenced_bus(
                record, 6, "LINE MUTUAL IMPEDANCE.BTO2", buses, path
            )
            line_1_circuit = record.values[2].strip() or "1"
            line_2_circuit = record.values[7].strip() or "1"
            impedances.append(
                LineMutualImpedance(
                    name=(
                        f"{line_1_from_bus.number}-{line_1_to_bus.number}"
                        f"#{line_1_circuit}|{line_2_from_bus.number}-"
                        f"{line_2_to_bus.number}#{line_2_circuit}"
                    ),
                    line_1_from_bus=line_1_from_bus,
                    line_1_to_bus=line_1_to_bus,
                    line_1_circuit=line_1_circuit,
                    line_1_start_percent=self._float(
                        record, 3, "LINE MUTUAL IMPEDANCE.INI1", path
                    ),
                    line_1_end_percent=self._float(
                        record, 4, "LINE MUTUAL IMPEDANCE.FIN1", path
                    ),
                    line_2_from_bus=line_2_from_bus,
                    line_2_to_bus=line_2_to_bus,
                    line_2_circuit=line_2_circuit,
                    line_2_start_percent=self._float(
                        record, 8, "LINE MUTUAL IMPEDANCE.INI2", path
                    ),
                    line_2_end_percent=self._float(
                        record, 9, "LINE MUTUAL IMPEDANCE.FIN2", path
                    ),
                    mutual_resistance=self._float(
                        record, 10, "LINE MUTUAL IMPEDANCE.R_PU", path
                    ),
                    mutual_reactance=self._float(
                        record, 11, "LINE MUTUAL IMPEDANCE.X_PU", path
                    ),
                    ext=self._source_ext(record),
                )
            )
        return impedances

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
    """Parse a NTW file into an ESCAPES power system."""
    return NTWParser().parse(source)
