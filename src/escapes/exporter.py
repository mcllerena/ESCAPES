"""Export solved power-flow results to an Excel workbook."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from escapes.models.static import (
    ACBranch,
    ACBus,
    ACBusTypes,
    ControllableSeriesCompensator,
    Generator,
    Line,
    Load,
    LTCTransformer,
    PhaseShiftingTransformer,
    SeriesCapacitor,
    StaticVARCompensator,
    Transformer2W,
    TransformerControl,
    TwoTerminalLCCLine,
)

if TYPE_CHECKING:
    from escapes.solvers._acdc import ACDCPowerFlowResult, LCCPowerFlowResult
    from escapes.solvers.nr import (
        ACBranchPowerFlowResult,
        ACBusPowerFlowResult,
        ACPFResult,
    )
    from escapes.system import PowerFlowCase

Row = Sequence[object]

FLOW_HEADERS = (
    "MW:From-To",
    "Mvar:From-To",
    "Power Factor:From-To",
    "F:Capac/Inductive",
    "MW:To-From",
    "Mvar:To-From",
    "Power Factor:To-From",
    "T:Capac/Inductive",
)
SHEET_HEADERS: dict[str, tuple[str, ...]] = {
    "Summary": ("Field", "Value"),
    "Buses": (
        "Bus",
        "Name",
        "Type",
        "Area",
        "InServ",
        "Vm(pu)",
        "Vm(kV)",
        "Va(deg)",
        "Pg(MW)",
        "Qg(MVAr)",
        "Pl(MW)",
        "Ql(MVAr)",
        "Vmin",
        "Vmax",
        "Violation",
        "RepresentativeBus",
        "Collapsed",
    ),
    "Generators": (
        "Bus",
        "Name",
        "Type",
        "Pg(MW)",
        "Qg(MVAr)",
        "Pmax(MW)",
        "Reserve(MW)",
        "Vm(pu)",
        "Va(deg)",
    ),
    "Loads": ("Bus", "Name", "Pl(MW)", "Ql(MVAr)", "Source"),
    "Lines": (
        "Line",
        "From",
        "To",
        "Circuit",
        "R(pu)",
        "X(pu)",
        "B(pu)",
        "Tap",
        "Shift(deg)",
        "Rate(MVA)",
        *FLOW_HEADERS,
        "Loading%",
        "P_loss(MW)",
        "Q_loss(MVAr)",
        "Violation",
    ),
    "Transformers": (
        "Device",
        "From",
        "To",
        "Circuit",
        "R(pu)",
        "X(pu)",
        "Tap",
        "Shift(deg)",
        "Rate(MVA)",
        *FLOW_HEADERS,
        "Loading%",
        "P_loss(MW)",
        "Q_loss(MVAr)",
        "Violation",
    ),
    "LTC": (
        "Device",
        "From",
        "To",
        "Circuit",
        "CtrlBus",
        "Tap",
        "TapMin",
        "TapMax",
        "Vtarget",
        *FLOW_HEADERS,
    ),
    "PST": (
        "Device",
        "From",
        "To",
        "Circuit",
        "CtrlBus",
        "Shift(deg)",
        "ShiftMin(deg)",
        "ShiftMax(deg)",
        "Ptarget(MW)",
        *FLOW_HEADERS,
    ),
    "LCC-HVDC": (
        "Bus#",
        "BusName",
        "Volt(pu)",
        "Type",
        "Pole#",
        "Control",
        "P(MW)",
        "Q(MVAr)",
        "Loss(MW)",
        "Vdc(kV)",
        "Idc(pu)",
        "Idc(A)",
        "Alpha(deg)",
        "Mu(deg)",
        "Phi(deg)",
        "Tap",
        "Status",
    ),
    "SVC": (
        "Device",
        "Bus",
        "CtrlBus",
        "Mode",
        "Qsvc(MVAr)",
        "Qmin(MVAr)",
        "Qmax(MVAr)",
        "Residual",
        "State",
    ),
    "CSC": (
        "Device",
        "From",
        "To",
        "Circuit",
        "Mode",
        "X(pu)",
        "Xmin(pu)",
        "Xmax(pu)",
        *FLOW_HEADERS,
        "Status",
    ),
}
_GENERATOR_TYPE_CODES = {
    "UNE": "Nuclear",
    "UHE": "Hydro",
    "PCH": "PCH",
    "CGH": "PCH",
    "UTE": "Thermal",
    "EOL": "Wind",
    "UFV": "PV",
    "BIO": "Biomass",
}
_CONTROL_NAMES = {"P": "Power", "I": "Current", "V": "Voltage", "F": "Angle"}


def default_results_filename(system: PowerFlowCase, result: object) -> str:
    """Return ``{case_name}_sol_{solver}_results.xlsx`` for a solved case."""
    source = getattr(system, "source_path", None)
    case_name = Path(source).stem if source is not None else str(system.name or "")
    case_name = re.sub(r"[^\w.-]+", "_", case_name).strip("_") or "case"
    return f"{case_name}_sol_{solver_tag(result)}_results.xlsx"


def solver_tag(result: object) -> str:
    """Return the short solver name used in exported file names."""
    method = getattr(result, "method", None)
    if isinstance(method, str):
        return method
    if type(result).__name__ == "FastDecoupledResult":
        return "fdnr"
    return "nr"


def export_results(
    system: PowerFlowCase,
    result: ACPFResult | ACDCPowerFlowResult,
    output_path: str | Path | None = None,
) -> Path:
    """Write solved results to an Excel workbook and return its path.

    The first sheet is a summary, followed by one sheet per component type.
    ``output_path`` may be a file name, a directory, or ``None``; a directory
    or ``None`` uses ``{case_name}_sol_{solver}_results.xlsx`` (in the
    current working directory when ``None``).
    """
    from openpyxl import Workbook

    path = _resolve_output_path(system, result, output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in _workbook_rows(system, result, path).items():
        headers = SHEET_HEADERS[name]
        sheet = workbook.create_sheet(name)
        sheet.freeze_panes = "A2"
        sheet.append(headers)
        for row in rows:
            sheet.append(tuple("" if value is None else value for value in row))
        for column, header in enumerate(headers, start=1):
            letter = sheet.cell(row=1, column=column).column_letter
            sheet.column_dimensions[letter].width = max(12, len(header) + 2)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"
    workbook.save(path)
    print(f'SUCCESS: Results exported to "{path}".')
    return path


def _resolve_output_path(
    system: PowerFlowCase, result: object, output_path: str | Path | None
) -> Path:
    default_name = default_results_filename(system, result)
    if output_path is None:
        return Path.cwd() / default_name
    path = Path(output_path)
    if path.is_dir() or (not path.suffix and not path.exists()):
        return path / default_name
    return path if path.suffix.casefold() == ".xlsx" else path.with_suffix(".xlsx")


def _workbook_rows(
    system: PowerFlowCase,
    result: ACPFResult | ACDCPowerFlowResult,
    path: Path,
) -> dict[str, list[Row]]:
    from escapes.solvers._acdc import ACDCPowerFlowResult

    if isinstance(result, ACDCPowerFlowResult):
        ac = result.ac_result
        lcc_results: tuple[LCCPowerFlowResult, ...] = result.lcc_results
    else:
        ac = result
        lcc_results = ()
    base = ac.settings.base_power_mva
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    solved = ac.buses_by_number
    sheets = {
        "Buses": _bus_rows(system, buses, solved, base, lcc_results),
        "Generators": _generator_rows(system, ac, base),
        "Loads": _load_rows(system),
        "Lines": _line_rows(system, ac, base),
        "Transformers": _transformer_rows(system, ac, base),
        "LTC": _ltc_rows(system, ac, base),
        "PST": _pst_rows(system, ac, base),
        "LCC-HVDC": _lcc_rows(system, buses, lcc_results, base),
        "SVC": _svc_rows(system, solved, base),
        "CSC": _csc_rows(system, ac, base),
    }
    final = ac.iterations[-1]
    available_branches = sum(
        branch.available
        for component_type in (Line, SeriesCapacitor, Transformer2W)
        for branch in system.get_components(component_type)
    )
    summary: list[Row] = [
        ("Case", str(getattr(system, "source_path", None) or system.name)),
        ("Workbook", str(path)),
        ("Method", _method_name(result)),
        ("Converged", bool(result.converged)),
        ("Iterations", result.iteration_count),
        (
            "Max Mismatch (pu)",
            max(final.max_active_mismatch_pu, final.max_reactive_mismatch_pu),
        ),
        ("Solve Time (s)", float(getattr(result, "solve_time_seconds", 0.0))),
        ("Base MVA", base),
        ("Buses", len(buses)),
        (
            "Buses After Reduction",
            len({bus.representative_bus or bus.number for bus in ac.buses}),
        ),
        ("Generators", len(sheets["Generators"])),
        ("Loads", len(sheets["Loads"])),
        ("Lines", available_branches),
        ("Lines After Reduction", len(ac.lines) + len(ac.transformers)),
        ("Transmission Lines", len(sheets["Lines"])),
        ("Transformers", len(sheets["Transformers"])),
        ("LTC", len(sheets["LTC"])),
        ("PST", len(sheets["PST"])),
        ("LCC-HVDC", len(lcc_results)),
        ("SVC", len(sheets["SVC"])),
        ("CSC", len(sheets["CSC"])),
        (
            "Voltage Upper Violations",
            sum(row[14] == "upper" for row in sheets["Buses"]),
        ),
        (
            "Voltage Lower Violations",
            sum(row[14] == "lower" for row in sheets["Buses"]),
        ),
        (
            "Line Flow Overloads",
            sum(row[-1] == "true" for row in sheets["Lines"])
            + sum(row[-1] == "true" for row in sheets["Transformers"]),
        ),
    ]
    if not result.converged:
        summary.insert(4, ("Message", result.message))
    return {"Summary": summary, **sheets}


def _method_name(result: object) -> str:
    tag = solver_tag(result)
    if tag in {"sequential", "unified"}:
        return f"NewtonRaphsonACPF ({tag} AC/DC)"
    if tag == "fdnr":
        return "FastDecoupledNewtonRaphsonACPF"
    return "NewtonRaphsonACPF"


def _bus_rows(
    system: PowerFlowCase,
    buses: dict[int, ACBus],
    solved: Mapping[int, ACBusPowerFlowResult],
    base: float,
    lcc_results: tuple[LCCPowerFlowResult, ...],
) -> list[Row]:
    loads: dict[int, list[float]] = {}
    for load in system.get_components(Load):
        if load.available:
            totals = loads.setdefault(load.bus.number, [0.0, 0.0])
            totals[0] += load.active_power * load.active_power_base
            totals[1] += load.reactive_power * load.reactive_power_base
    converters: dict[int, list[float]] = {}
    for item in lcc_results:
        for bus, active, reactive in (
            (
                item.rectifier_bus,
                -item.rectifier_power_mw,
                -item.rectifier_reactive_power_mvar,
            ),
            (
                item.inverter_bus,
                item.inverter_power_mw,
                -item.inverter_reactive_power_mvar,
            ),
        ):
            totals = converters.setdefault(bus, [0.0, 0.0])
            totals[0] += active
            totals[1] += reactive
    rows: list[Row] = []
    for number in sorted(buses):
        bus = buses[number]
        state = solved.get(number)
        load_mw, load_mvar = loads.get(number, (0.0, 0.0))
        if state is None:
            rows.append(
                (
                    number,
                    bus.name,
                    bus.bus_type.name,
                    bus.area,
                    False,
                    *(None,) * 5,
                    load_mw,
                    load_mvar,
                    bus.min_voltage_pu,
                    bus.max_voltage_pu,
                    "",
                    None,
                    False,
                )
            )
            continue
        dc_mw, dc_mvar = converters.get(number, (0.0, 0.0))
        voltage = state.voltage_magnitude_pu
        violation = ""
        if bus.max_voltage_pu is not None and voltage > bus.max_voltage_pu + 1e-9:
            violation = "upper"
        elif bus.min_voltage_pu is not None and voltage < bus.min_voltage_pu - 1e-9:
            violation = "lower"
        rows.append(
            (
                number,
                bus.name,
                state.bus_type.name,
                bus.area,
                True,
                voltage,
                voltage * bus.base_voltage_kv if bus.base_voltage_kv else None,
                state.voltage_angle_degrees,
                state.active_power_injection_pu * base + load_mw - dc_mw,
                state.reactive_power_injection_pu * base + load_mvar - dc_mvar,
                load_mw,
                load_mvar,
                bus.min_voltage_pu,
                bus.max_voltage_pu,
                violation,
                state.representative_bus or number,
                state.collapsed,
            )
        )
    return rows


def generator_type(bus_name: str) -> str:
    """Return the technology from an ONS bus-name code, or ``Unknown``."""
    for code, technology in _GENERATOR_TYPE_CODES.items():
        if code in bus_name.upper():
            return technology
    return "Unknown"


def _generator_rows(system: PowerFlowCase, ac: ACPFResult, base: float) -> list[Row]:
    components = {
        generator.name: generator for generator in system.get_components(Generator)
    }
    solved = ac.buses_by_number
    rows: list[Row] = []
    for item in ac.generators:
        component = components.get(item.name)
        bus = solved.get(item.bus_number)
        active = (
            item.active_power_pu * base if item.active_power_pu is not None else None
        )
        reactive = (
            item.reactive_power_pu * base
            if item.reactive_power_pu is not None
            else None
        )
        maximum = (
            component.max_active_power * component.active_power_base
            if component is not None and component.max_active_power is not None
            else None
        )
        bus_name = component.bus.name if component is not None else str(item.bus_number)
        rows.append(
            (
                item.bus_number,
                bus_name,
                generator_type(bus_name),
                active,
                reactive,
                maximum,
                maximum - active
                if maximum is not None and active is not None
                else None,
                bus.voltage_magnitude_pu if bus is not None else None,
                bus.voltage_angle_degrees if bus is not None else None,
            )
        )
    return rows


def _load_rows(system: PowerFlowCase) -> list[Row]:
    return [
        (
            load.bus.number,
            load.bus.name,
            load.active_power * load.active_power_base,
            load.reactive_power * load.reactive_power_base,
            load.name,
        )
        for load in sorted(
            system.get_components(Load), key=lambda item: (item.bus.number, item.name)
        )
        if load.available
    ]


def _flow_values(item: ACBranchPowerFlowResult, base: float) -> tuple[object, ...]:
    from_mw = item.active_power_from_pu * base
    from_mvar = item.reactive_power_from_pu * base
    to_mw = item.active_power_to_pu * base
    to_mvar = item.reactive_power_to_pu * base
    return (
        from_mw,
        from_mvar,
        _power_factor(from_mw, from_mvar),
        _reactive_type(from_mw, from_mvar),
        to_mw,
        to_mvar,
        _power_factor(to_mw, to_mvar),
        _reactive_type(to_mw, to_mvar),
    )


def _power_factor(active_mw: float, reactive_mvar: float) -> float:
    if active_mw <= 1e-9:
        return 0.0
    apparent = math.hypot(active_mw, reactive_mvar)
    return active_mw / apparent if apparent > 1e-12 else 0.0


def _reactive_type(active_mw: float, reactive_mvar: float) -> str:
    if active_mw <= 1e-9:
        return "-"
    if reactive_mvar > 1e-9:
        return "Cap"
    if reactive_mvar < -1e-9:
        return "Ind"
    return "-"


def _loading(item: ACBranchPowerFlowResult, rating_mva: float | None, base: float):
    if not rating_mva:
        return 0.0
    from_flow = math.hypot(item.active_power_from_pu, item.reactive_power_from_pu)
    to_flow = math.hypot(item.active_power_to_pu, item.reactive_power_to_pu)
    return 100.0 * max(from_flow, to_flow) * base / rating_mva


def _rating(component: object) -> float | None:
    capacity = getattr(component, "normal_capacity", None)
    if capacity is None:
        return None
    return capacity * getattr(component, "base_power", 100.0)


def _components_by_name(
    system: PowerFlowCase, component_types: Iterable[type[ACBranch]]
) -> dict[str, ACBranch]:
    return {
        component.name: component
        for component_type in component_types
        for component in system.get_components(component_type)
    }


def _branch_rows(
    results: Iterable[ACBranchPowerFlowResult],
    components: dict[str, ACBranch],
    base: float,
    *,
    include_charging: bool,
) -> list[Row]:
    rows: list[Row] = []
    for item in results:
        component = components.get(item.name)
        if component is None:
            continue
        rating = _rating(component)
        loading = _loading(item, rating, base)
        parameters: tuple[object, ...] = (
            component.resistance_pu,
            component.reactance_pu,
        )
        if include_charging:
            parameters += (component.susceptance * component.susceptance_base / base,)
        rows.append(
            (
                len(rows) + 1,
                item.from_bus,
                item.to_bus,
                item.circuit,
                *parameters,
                item.tap_pu if item.tap_pu is not None else 1.0,
                item.phase_shift_degrees or 0.0,
                rating,
                *_flow_values(item, base),
                loading,
                (item.active_power_from_pu + item.active_power_to_pu) * base,
                (item.reactive_power_from_pu + item.reactive_power_to_pu) * base,
                "true" if loading > 100.0 else "false",
            )
        )
    return rows


def _line_rows(system: PowerFlowCase, ac: ACPFResult, base: float) -> list[Row]:
    components = _components_by_name(system, (Line, SeriesCapacitor))
    return _branch_rows(ac.lines, components, base, include_charging=True)


def _transformer_rows(system: PowerFlowCase, ac: ACPFResult, base: float) -> list[Row]:
    components = _components_by_name(system, (Transformer2W,))
    return _branch_rows(ac.transformers, components, base, include_charging=False)


def _ltc_rows(system: PowerFlowCase, ac: ACPFResult, base: float) -> list[Row]:
    solved = ac.buses_by_number
    results = {item.name: item for item in ac.transformers}
    rows: list[Row] = []
    for component in system.get_components(LTCTransformer):
        item = results.get(component.name)
        if item is None or component.min_tap_pu is None or component.max_tap_pu is None:
            continue
        controlled = component.controlled_bus
        target = solved.get(controlled.number) if controlled is not None else None
        rows.append(
            (
                len(rows) + 1,
                item.from_bus,
                item.to_bus,
                item.circuit,
                controlled.number if controlled is not None else None,
                item.tap_pu,
                component.min_tap_pu,
                component.max_tap_pu,
                target.voltage_magnitude_pu if target is not None else None,
                *_flow_values(item, base),
            )
        )
    return rows


def _pst_rows(system: PowerFlowCase, ac: ACPFResult, base: float) -> list[Row]:
    results = {item.name: item for item in ac.transformers}
    controls = {
        control.transformer.uuid: control
        for control in system.get_components(TransformerControl)
        if control.transformer is not None
    }
    rows: list[Row] = []
    for component in system.get_components(PhaseShiftingTransformer):
        item = results.get(component.name)
        if item is None:
            continue
        control = controls.get(component.uuid)
        measurement = (
            control.measurement_bus if control is not None else None
        ) or component.from_bus
        rows.append(
            (
                len(rows) + 1,
                item.from_bus,
                item.to_bus,
                item.circuit,
                measurement.number,
                item.phase_shift_degrees,
                control.min_phase_shift if control is not None else None,
                control.max_phase_shift if control is not None else None,
                control.specified_value
                if control is not None
                and control.phase_control_type.strip().upper() == "P"
                else None,
                *_flow_values(item, base),
            )
        )
    return rows


def _lcc_rows(
    system: PowerFlowCase,
    buses: dict[int, ACBus],
    lcc_results: tuple[LCCPowerFlowResult, ...],
    base: float,
) -> list[Row]:
    solved = {item.name: item for item in lcc_results}
    rows: list[Row] = []
    for pole, line in enumerate(system.get_components(TwoTerminalLCCLine), start=1):
        if line.line_data is not None:
            pole = line.line_data.number
            nominal_kv = line.line_data.voltage
            power_base = line.line_data.power_base
        elif line.ntw_dclink is not None:
            nominal_kv = line.ntw_dclink.nominal_voltage_kv
            power_base = line.capacity
        else:
            nominal_kv = power_base = None
        item = solved.get(line.name)
        terminals = (
            ("Rectifier", line.rectifier_control, _terminal_bus(line, "R")),
            ("Inverter", line.inverter_control, _terminal_bus(line, "I")),
        )
        if item is None:
            for kind, _, bus_number in terminals:
                rows.append(
                    (
                        bus_number,
                        buses[bus_number].name if bus_number in buses else None,
                        *(None,) * 1,
                        kind,
                        pole,
                        *(None,) * 11,
                        "OFF",
                    )
                )
            continue
        for kind, control, bus_number in terminals:
            rectifier = kind == "Rectifier"
            sign = 1.0 if rectifier else -1.0
            power = item.rectifier_power_mw if rectifier else item.inverter_power_mw
            reactive = (
                item.rectifier_reactive_power_mvar
                if rectifier
                else item.inverter_reactive_power_mvar
            )
            dc_voltage = (
                item.rectifier_voltage_kv if rectifier else item.inverter_voltage_kv
            )
            control_type = (
                item.rectifier_control if rectifier else item.inverter_control
            )
            control_name = _CONTROL_NAMES.get(control_type, control_type)
            if (
                control_type == "V"
                and control is not None
                and control.slack.strip().upper() == "F"
            ):
                control_name = "Slack"
            rows.append(
                (
                    bus_number,
                    buses[bus_number].name if bus_number in buses else None,
                    dc_voltage / nominal_kv if nominal_kv else None,
                    kind,
                    pole,
                    control_name,
                    sign * power,
                    reactive,
                    item.dc_loss_mw,
                    dc_voltage,
                    sign * item.current_ka * nominal_kv / power_base
                    if nominal_kv and power_base
                    else None,
                    sign * item.current_ka * 1000.0,
                    item.rectifier_angle_degrees
                    if rectifier
                    else item.inverter_angle_degrees,
                    item.rectifier_overlap_degrees
                    if rectifier
                    else item.inverter_overlap_degrees,
                    math.degrees(math.atan2(reactive, abs(power))),
                    item.rectifier_tap_pu if rectifier else item.inverter_tap_pu,
                    "ON",
                )
            )
    return rows


def _terminal_bus(line: TwoTerminalLCCLine, mode: str) -> int | None:
    if line.ntw_dclink is not None:
        terminal = (
            line.ntw_dclink.rectifier if mode == "R" else line.ntw_dclink.inverter
        )
        return terminal.ac_bus.number
    station = line.rectifier if mode == "R" else line.inverter
    return station.ac_bus.number if station is not None else None


def _svc_rows(
    system: PowerFlowCase, solved: Mapping[int, ACBusPowerFlowResult], base: float
) -> list[Row]:
    rows: list[Row] = []
    for svc in system.get_components(StaticVARCompensator):
        controlled = svc.controlled_bus or svc.bus
        in_service = svc.available and svc.state.strip().upper() != "D"
        reactive = _svc_reactive_power(svc, solved, base) if in_service else None
        state = "OutSvc"
        if reactive is not None:
            state = "Free"
            device_voltage = solved[svc.bus.number].voltage_magnitude_pu
            if (
                svc.min_reactive_generation is not None
                and reactive <= svc.min_reactive_generation * device_voltage**2 + 1e-6
            ):
                state = "Qmin"
            elif (
                svc.max_reactive_generation is not None
                and reactive >= svc.max_reactive_generation * device_voltage**2 - 1e-6
            ):
                state = "Qmax"
        rows.append(
            (
                len(rows) + 1,
                svc.bus.number,
                controlled.number,
                svc.control_mode,
                reactive,
                svc.min_reactive_generation,
                svc.max_reactive_generation,
                None,
                state,
            )
        )
    return rows


def _svc_reactive_power(
    svc: StaticVARCompensator, solved: Mapping[int, ACBusPowerFlowResult], base: float
) -> float | None:
    """Return the SVC output at the solved voltages, as modeled by the solver."""
    device = solved.get(svc.bus.number)
    controlled = solved.get((svc.controlled_bus or svc.bus).number)
    if device is None or controlled is None:
        return None
    slope = (svc.slope or 0.0) * 0.01
    if device.bus_type != ACBusTypes.PQ or abs(slope) <= 1e-12:
        return svc.reactive_generation
    reference = (svc.controlled_bus or svc.bus).voltage_pu
    control_voltage = controlled.voltage_magnitude_pu
    device_voltage = device.voltage_magnitude_pu
    if svc.control_mode.strip().upper() == "I":
        reactive = (reference - control_voltage) * device_voltage / slope * base
    else:
        reactive = (reference - control_voltage) / slope * base
    lower = (
        svc.min_reactive_generation * device_voltage**2
        if svc.min_reactive_generation is not None
        else -math.inf
    )
    upper = (
        svc.max_reactive_generation * device_voltage**2
        if svc.max_reactive_generation is not None
        else math.inf
    )
    return min(max(reactive, lower), upper)


def _csc_rows(system: PowerFlowCase, ac: ACPFResult, base: float) -> list[Row]:
    by_name = {item.name: item for item in ac.lines}
    by_key = {
        (item.from_bus, item.to_bus, item.circuit.strip()): item
        for item in (*ac.lines, *ac.transformers)
    }
    rows: list[Row] = []
    for compensator in system.get_components(ControllableSeriesCompensator):
        if compensator.state.strip().upper() == "D" or not compensator.available:
            status = "OutSvc"
        elif compensator.bypass.strip().upper() == "L":
            status = "Bypassed"
        else:
            status = "InSvc"
        key = (
            compensator.from_bus.number,
            compensator.to_bus.number,
            compensator.circuit.strip(),
        )
        item = by_name.get(f"{compensator.name}-series") or by_key.get(key)
        reactance = (
            (compensator.initial_reactance or 0.0) / 100.0 if status == "InSvc" else 0.0
        )
        rows.append(
            (
                len(rows) + 1,
                key[0],
                key[1],
                compensator.circuit,
                compensator.control_mode,
                reactance,
                compensator.min_reactance / 100.0,
                compensator.max_reactance / 100.0,
                *(
                    _flow_values(item, base)
                    if item is not None and status == "InSvc"
                    else (None,) * len(FLOW_HEADERS)
                ),
                status,
            )
        )
    return rows
