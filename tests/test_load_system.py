"""Tests for the public system-loading API."""

from pathlib import Path

import pytest

from escapes import load_system
from escapes.system import PWFSystem

_FIXTURES = Path(__file__).parent / "data" / "pwf"


def test_load_system_dispatches_pwf_files() -> None:
    system = load_system(_FIXTURES / "d_9nodes.pwf")

    assert isinstance(system, PWFSystem)


@pytest.mark.parametrize("filename", ["case.mat", "case"])
def test_load_system_rejects_unsupported_extensions(filename: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        load_system(Path(filename))

    assert "currently supported: .pwf" in str(exc_info.value)
