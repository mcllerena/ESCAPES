"""Shared PWF schema and parsing constants."""

import re

DEFAULT_POWER_BASE_MVA = 100.0
DEFAULT_NR_MAX_ITERATIONS = 20
DEFAULT_NR_TOLERANCE_PU = 1e-3
DEFAULT_NR_ENFORCE_Q_LIMITS = False
DEFAULT_NR_Q_LIMIT_TOLERANCE_MVAR = 0.0
DEFAULT_NR_FLAT_START = False
DEFAULT_NR_STEP_LIMITS = False
DEFAULT_NR_MAX_ANGLE_STEP_RAD = 0.05
DEFAULT_NR_MAX_VOLTAGE_STEP_PU = 0.05
DEFAULT_NR_MIN_VOLTAGE_PU = 0.5
DEFAULT_NR_MAX_VOLTAGE_PU = 1.5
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
