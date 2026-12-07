"""Tests for the public system-loading API."""

from pathlib import Path

import pytest

from escapes import load_system
from escapes.system import PowerFlowCase

_FIXTURES = Path(__file__).parent / "data" / "pwf"
_NTW_FIXTURE = Path(__file__).parent / "data" / "ntw" / "9bus.ntw"


def test_load_system_dispatches_pwf_files() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    assert isinstance(system, PowerFlowCase)


def test_load_system_dispatches_ntw_files() -> None:
    system = load_system(_NTW_FIXTURE)

    assert isinstance(system, PowerFlowCase)


@pytest.mark.parametrize(
    ("source", "filename"),
    [
        (_FIXTURES / "d_9nodes.pwf", "d_9nodes.pwf"),
        (_NTW_FIXTURE, "9bus.ntw"),
    ],
)
def test_load_system_prints_parse_duration(
    source: Path, filename: str, capsys: pytest.CaptureFixture[str]
) -> None:
    system = load_system(source)

    assert isinstance(system, PowerFlowCase)
    output = capsys.readouterr().out.strip()
    prefix = f'SUCCESS: File "{filename}" parsed in '
    assert output.startswith(prefix)
    duration = output.removeprefix(prefix).removesuffix(" seconds.")
    assert float(duration) >= 0.0


@pytest.mark.parametrize("filename", ["case.mat", "case"])
def test_load_system_rejects_unsupported_extensions(
    filename: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError) as exc_info:
        load_system(Path(filename))

    assert "currently supported: .pwf, .ntw" in str(exc_info.value)
    assert capsys.readouterr().out == ""
