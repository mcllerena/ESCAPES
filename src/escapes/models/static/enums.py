"""Enums used by static power-system models."""

from enum import StrEnum


class OptionState(StrEnum):
    """Activation state for PWF power-flow options."""

    ACTIVATED = "L"
    DEACTIVATED = "D"
