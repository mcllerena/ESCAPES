"""Tests for the generic ESCAPES system summary."""

import pytest

from escapes.models.static import ACBus
from escapes.system import PWFSystem


def test_system_info_uses_generic_component_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    system = PWFSystem(name="test")
    system.add_components(ACBus(name="bus-1", number=1))

    system.info()
    output = capsys.readouterr().out

    assert "Components attached" in output
    assert "ACBus" in output
    assert "Power Flow Information" not in output
