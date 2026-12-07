"""ESCAPES system extensions and generic system summary."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from infrasys.system import System as InfraSysSystem
from infrasys.system import SystemInfo as InfraSysSystemInfo
from r2x_core.units import UnitSystem as R2XUnitSystem
from r2x_core.units import set_unit_system

if TYPE_CHECKING:
    from infrasys import Component


class UnitSystem(str, Enum):
    """Preferred unit display mode for a power-system model."""

    PER_UNIT = "per_unit"
    DEVICE_BASE = "device_base"
    NATURAL_UNITS = "natural_units"


_DISPLAY_UNIT_SYSTEMS = {
    UnitSystem.PER_UNIT: R2XUnitSystem.SYSTEM_BASE,
    UnitSystem.DEVICE_BASE: R2XUnitSystem.DEVICE_BASE,
    UnitSystem.NATURAL_UNITS: R2XUnitSystem.NATURAL_UNITS,
}


class SystemInfo(InfraSysSystemInfo):
    """Generic ESCAPES system summary based on the infrasys implementation."""


class PWFSystem(InfraSysSystem):
    """infrasys ``System`` that retains PWF parser context."""

    def __init__(
        self,
        *args,
        units: UnitSystem | str = UnitSystem.PER_UNIT,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._pwf_source: Path | None = None
        self._components_by_block: dict[str, list[Component]] = {}
        self._component_classes: dict[str, type[Component]] = {}
        self.units = units

    @property
    def units(self) -> UnitSystem:
        return self._units

    @units.setter
    def units(self, value: UnitSystem | str) -> None:
        self._units = UnitSystem(value)
        set_unit_system(_DISPLAY_UNIT_SYSTEMS[self._units])

    def attach_parse_context(
        self,
        source: Path,
        components_by_block: dict[str, list[Component]],
        component_classes: dict[str, type[Component]],
    ) -> None:
        """Retain the parsed records required by in-process numerical models."""
        self._pwf_source = source
        self._components_by_block = components_by_block
        self._component_classes = component_classes

    def info(self) -> None:
        SystemInfo(system=self).render()
