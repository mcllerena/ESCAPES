"""Tests for the Excel results exporter."""

from pathlib import Path

import pytest
from openpyxl import load_workbook
from test_acdc import _lcc_case

from escapes import export_results, load_system
from escapes.exporter import SHEET_HEADERS, default_results_filename, generator_type
from escapes.models.static import (
    ACBus,
    ControllableSeriesCompensator,
    LTCTransformer,
    PhaseShiftingTransformer,
    StaticVARCompensator,
    TransformerControl,
)
from escapes.solvers import FastDecoupledNewtonRaphsonACPF, NewtonRaphsonACPF

_FIXTURES = Path(__file__).parent / "data" / "pwf"


def _sheet_rows(path: Path, name: str) -> list[tuple[object, ...]]:
    return list(load_workbook(path, read_only=True)[name].iter_rows(values_only=True))


def test_export_uses_default_name_and_writes_every_sheet(tmp_path: Path) -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    result = NewtonRaphsonACPF().solve(system)

    path = export_results(system, result, tmp_path)

    assert path == tmp_path / "d_9nodes_sol_nr_results.xlsx"
    workbook = load_workbook(path, read_only=True)
    assert workbook.sheetnames == list(SHEET_HEADERS)
    assert workbook.sheetnames[0] == "Summary"
    assert "LCC-HVDC" in workbook.sheetnames
    for name, headers in SHEET_HEADERS.items():
        assert next(workbook[name].iter_rows(values_only=True)) == headers
    summary = dict(_sheet_rows(path, "Summary")[1:])
    assert summary["Converged"] is True
    assert summary["Buses"] == len(result.buses)
    buses = _sheet_rows(path, "Buses")[1:]
    assert [row[0] for row in buses] == sorted(bus.number for bus in result.buses)


def test_export_accepts_custom_file_name_and_names_the_solver(
    tmp_path: Path,
) -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    result = FastDecoupledNewtonRaphsonACPF().solve(system)

    path = export_results(system, result, tmp_path / "nested" / "my_results")

    assert path == tmp_path / "nested" / "my_results" / "d_9nodes_sol_fdnr_results.xlsx"
    custom = export_results(system, result, tmp_path / "custom.xlsx")
    assert custom == tmp_path / "custom.xlsx"
    assert custom.exists()


def test_export_reports_lcc_converters_and_nonconverged_runs(
    tmp_path: Path,
) -> None:
    system, line = _lcc_case()
    result = NewtonRaphsonACPF(approach="sequential").solve(system)

    path = export_results(system, result, tmp_path / "acdc.xlsx")

    rows = _sheet_rows(path, "LCC-HVDC")[1:]
    assert [row[3] for row in rows] == ["Rectifier", "Inverter"]
    assert all(row[-1] == "ON" for row in rows)
    (lcc,) = result.lcc_results
    assert rows[0][6] == pytest.approx(lcc.rectifier_power_mw)
    assert rows[1][6] == pytest.approx(-lcc.inverter_power_mw)
    assert default_results_filename(system, result).endswith(
        "_sol_sequential_results.xlsx"
    )

    failed = NewtonRaphsonACPF(max_iterations=0).solve(system)
    summary = dict(
        _sheet_rows(export_results(system, failed, tmp_path / "f.xlsx"), "Summary")[1:]
    )
    assert summary["Converged"] is False
    assert "did not converge" in summary["Message"]


@pytest.mark.parametrize(
    ("bus_name", "expected"),
    [
        ("ANGRA1UNE001", "Nuclear"),
        ("IPU-50UHE009", "Hydro"),
        ("RVT1-1EOL030", "Wind"),
        ("CMACAC-RJ069", "Unknown"),
    ],
)
def test_generator_type_uses_ons_bus_name_codes(bus_name: str, expected: str) -> None:
    assert generator_type(bus_name) == expected


def _rows_by_header(path: Path, name: str) -> list[dict[str, object]]:
    header, *rows = _sheet_rows(path, name)
    return [dict(zip(header, row, strict=True)) for row in rows]


def test_export_reports_svc_and_csc_devices(tmp_path: Path) -> None:
    system = load_system(_FIXTURES / "d_33nodes_facts.pwf")
    result = NewtonRaphsonACPF().solve(system)

    path = export_results(system, result, tmp_path / "facts.xlsx")

    svcs = _rows_by_header(path, "SVC")
    assert len(svcs) == len(list(system.get_components(StaticVARCompensator)))
    assert {row["State"] for row in svcs} <= {"Free", "Qmin", "Qmax", "OutSvc"}
    assert all(isinstance(row["Qsvc(MVAr)"], float) for row in svcs)
    cscs = _rows_by_header(path, "CSC")
    assert len(cscs) == len(list(system.get_components(ControllableSeriesCompensator)))
    in_service = [row for row in cscs if row["Status"] == "InSvc"]
    assert in_service and all(row["MW:From-To"] is not None for row in in_service)


def test_export_reports_controls_and_out_of_service_equipment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")
    buses = {bus.number: bus for bus in system.get_components(ACBus)}
    ltc = next(
        item
        for item in system.get_components(LTCTransformer)
        if item.from_bus.number == 1
    )
    ltc.min_tap_pu, ltc.max_tap_pu, ltc.controlled_bus = 0.9, 1.1, buses[3]
    shifter = PhaseShiftingTransformer(
        name="Exported phase shifter",
        from_bus=buses[3],
        to_bus=buses[4],
        resistance_pu=0.01,
        reactance_pu=0.1,
        phase_shift_degrees=2.0,
    )
    control = TransformerControl(
        name="Exported phase control",
        from_bus=buses[3],
        to_bus=buses[4],
        transformer=shifter,
        phase_control_type="P",
        specified_value=25.0,
        measurement_bus=buses[4],
        min_phase_shift=-10.0,
        max_phase_shift=10.0,
    )
    bypassed = ControllableSeriesCompensator(
        name="Bypassed CSC",
        from_bus=buses[3],
        to_bus=buses[5],
        circuit="5",
        bypass="L",
        initial_reactance=-1.0,
    )
    switched_off = ControllableSeriesCompensator(
        name="Switched-off CSC", from_bus=buses[6], to_bus=buses[8], state="D"
    )
    svc_off = StaticVARCompensator(
        name="Switched-off SVC", bus=buses[5], group=1, units=1, state="D"
    )
    system.add_components(shifter, control, bypassed, switched_off, svc_off)
    island = ACBus(name="Disconnected", number=99, available=False)
    system.add_components(island)
    result = NewtonRaphsonACPF().solve(system)
    monkeypatch.chdir(tmp_path)

    path = export_results(system, result)

    assert path == tmp_path / "d_9nodes_sol_nr_results.xlsx"
    (pst,) = _rows_by_header(path, "PST")
    assert pst["CtrlBus"] == 4
    assert pst["Ptarget(MW)"] == pytest.approx(25.0)
    assert (pst["ShiftMin(deg)"], pst["ShiftMax(deg)"]) == (-10.0, 10.0)
    (ltc_row,) = _rows_by_header(path, "LTC")
    assert (ltc_row["CtrlBus"], ltc_row["TapMin"], ltc_row["TapMax"]) == (3, 0.9, 1.1)
    assert ltc_row["Vtarget"] == pytest.approx(
        result.buses_by_number[3].voltage_magnitude_pu
    )
    statuses = {row["From"]: row["Status"] for row in _rows_by_header(path, "CSC")}
    assert statuses == {3: "Bypassed", 6: "OutSvc"}
    (svc,) = _rows_by_header(path, "SVC")
    assert svc["State"] == "OutSvc"
    island_row = _rows_by_header(path, "Buses")[-1]
    assert (island_row["Bus"], island_row["InServ"]) == (99, False)
    summary = dict(_sheet_rows(path, "Summary")[1:])
    assert summary["PST"] == 1 and summary["CSC"] == 2
