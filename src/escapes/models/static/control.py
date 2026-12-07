"""Power-flow options and program constants."""

from escapes.models.static.base import BaseComponent
from escapes.models.static.enums import OptionState


class PowerFlowOption(BaseComponent):
    """A PWF power-flow execution option and its activation state."""

    option: str
    state: OptionState = OptionState.ACTIVATED
    description: str | None = None


class ProgramConstant(BaseComponent):
    """A DCTE program constant override."""

    mnemonic: str
    value: float
    description: str | None = None
