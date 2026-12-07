"""ESCAPES system extensions and generic system summary."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from infrasys.system import (
    System as InfraSysSystem,
)
from infrasys.system import (
    SystemInfo as InfraSysSystemInfo,
)
from infrasys.system import (
    Table,
    _pprint,
    from_iso_8601,
)
from r2x_core.units import UnitSystem as R2XUnitSystem
from r2x_core.units import set_unit_system

from escapes.constants import POWER_FLOW_COMPONENT_TYPES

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

    def render(self) -> None:
        """Render the summary, moving PWF settings counts into the system table."""
        (
            component_count,
            time_series_count,
            component_type_count,
            time_series_type_count,
        ) = self.extract_system_counts()
        system_component_counts = {
            component_type: component_type_count[component_type]
            for component_type in POWER_FLOW_COMPONENT_TYPES
            if component_type in component_type_count
        }
        if not system_component_counts:
            super().render()
            return

        owner_type_count = self._get_owner_type_counts(component_type_count)
        component_table_counts = component_type_count.copy()
        for component_type in system_component_counts:
            component_table_counts.pop(component_type)

        system_table = Table(
            title="System",
            show_header=True,
            title_justify="left",
            title_style="bold",
        )
        system_table.add_column("Property")
        system_table.add_column("Value", justify="right")
        system_table.add_row("System name", self.system.name)
        system_table.add_row("Data format version", self.system._data_format_version)
        system_table.add_row("Components attached", f"{component_count}")
        for component_type in POWER_FLOW_COMPONENT_TYPES:
            if component_type in system_component_counts:
                system_table.add_row(
                    component_type, f"{system_component_counts[component_type]}"
                )
        system_table.add_row("Time Series attached", f"{time_series_count}")
        total_suppl_attrs = self.system.get_num_supplemental_attributes()
        system_table.add_row("Supplemental Attributes attached", f"{total_suppl_attrs}")
        system_table.add_row("Description", self.system.description)
        _pprint(system_table)

        component_table = Table(
            title="Component Information",
            show_header=True,
            title_justify="left",
            title_style="bold",
        )
        component_table.add_column("Type", min_width=20)
        component_table.add_column("Count", justify="right")
        for component_type, count in sorted(component_table_counts.items()):
            component_table.add_row(f"{component_type}", f"{count}")
        if component_table.rows:
            _pprint(component_table)

        time_series_table = Table(
            title="Time Series Summary",
            show_header=True,
            title_justify="left",
            title_style="bold",
        )
        time_series_table.add_column("Owner Type", min_width=20)
        time_series_table.add_column("Time Series Type", justify="right")
        time_series_table.add_column("Initial time", justify="right")
        time_series_table.add_column("Resolution", justify="right")
        time_series_table.add_column("No. Components", justify="right")
        time_series_table.add_column("No. Components with Time Series", justify="right")
        for (
            component_type,
            time_series_type,
            time_series_start_time,
            time_series_resolution,
        ), series_count in sorted(
            time_series_type_count.items(),
            key=lambda item: tuple(v if v is not None else "" for v in item[0]),
        ):
            owner_count = owner_type_count.get(component_type, 0)
            time_series_table.add_row(
                f"{component_type}",
                f"{time_series_type}",
                f"{time_series_start_time}"
                if time_series_start_time is not None
                else "N/A",
                f"{from_iso_8601(time_series_resolution)}"
                if time_series_resolution is not None
                else "N/A",
                f"{owner_count}",
                f"{series_count}",
            )
        if time_series_table.rows:
            _pprint(time_series_table)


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
