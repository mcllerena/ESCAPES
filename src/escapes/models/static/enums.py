"""Enums used by static power-system models."""

from enum import StrEnum


class ACBusTypes(StrEnum):
    """Bus categories for load-flow calculations.

    In PCM translations, most buses are PV.
    """

    PV = "PV"
    PQ = "PQ"
    REF = "REF"
    SLACK = "SLACK"
    ISOLATED = "ISOLATED"


class OptionState(StrEnum):
    """Activation state for PWF power-flow options."""

    ACTIVATED = "L"
    DEACTIVATED = "D"
