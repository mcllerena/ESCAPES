"""NTW FACTS-device models."""

from typing import Annotated

from r2x_core.units import Unit

from escapes.models.static.base import BaseComponent
from escapes.models.static.bus import ACBus


class FACTSDevices(BaseComponent):
    """A device record from the NTW FACTS section."""

    send_bus: ACBus
    terminal_bus: ACBus
    crc: int
    device_type: int
    pref_mw: Annotated[float, Unit("MW")]
    qref_mvar: Annotated[float, Unit("MVAr")]
    vset_pu: Annotated[float, Unit("pu")]
    ishtmax_mva: Annotated[float, Unit("MVA")]
    ptrxmax_mw: Annotated[float, Unit("MW")]
    vtmin_pu: Annotated[float, Unit("pu")]
    vtmax_pu: Annotated[float, Unit("pu")]
    vcmax_pu: Annotated[float, Unit("pu")]
    vcmin_pu: Annotated[float, Unit("pu")]
    icmax_mva: Annotated[float, Unit("MVA")]
    icemr_mva: Annotated[float, Unit("MVA")]
    icmin_mva: Annotated[float, Unit("MVA")]
    xc_pu: Annotated[float, Unit("pu")]
    droop: float
    curovr: float
    iini: float
    iinc: float
    ioffi: float
    ioffc: float
    status: int
    owner: int
