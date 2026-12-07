"""Shared PWF schema and parsing constants."""

import re

DEFAULT_POWER_BASE_MVA = 100.0
PWF_SCHEMA_RESOURCE = ("config", "pwf_schema.json")
POWER_FLOW_PAIR_SECTIONS = frozenset({"DCTE", "DOPC"})
POWER_FLOW_COMPONENT_TYPES = ("PowerFlowOption", "ProgramConstant")
IMPLICIT_DECIMAL_PATTERN = re.compile(
    r"implicit decimal point between columns (\d+) and (\d+)", re.IGNORECASE
)
IDENTIFIER_FIELDS = frozenset(
    {
        "area",
        "area_number",
        "bus",
        "controlled_bus",
        "from_bus",
        "number",
        "to_bus",
    }
)
