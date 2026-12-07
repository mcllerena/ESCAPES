"""Shared models for static power-system components."""

from typing import Any

from infrasys import Component
from pydantic import Field
from r2x_core.units import HasUnits


class BaseComponent(HasUnits, Component):
    """Common metadata for components that belong to an infrasys system."""

    available: bool = True
    ext: dict[str, Any] = Field(default_factory=dict)

    def __repr_args__(self) -> list[tuple[str | None, Any]]:
        args = super().__repr_args__()
        unit_fields = type(self).unit_specs
        return [
            (field_name, self._round_unit_display(value))
            if field_name in unit_fields
            else (field_name, value)
            for field_name, value in args
        ]

    @staticmethod
    def _round_unit_display(value: Any) -> Any:
        if not isinstance(value, str):
            return value

        number, separator, unit = value.partition(" ")
        try:
            rounded = round(float(number), 4)
        except ValueError:
            return value

        if rounded == 0:
            rounded = 0.0
        formatted = f"{rounded:.4f}".rstrip("0")
        if formatted.endswith("."):
            formatted += "0"
        return f"{formatted}{separator}{unit}"
