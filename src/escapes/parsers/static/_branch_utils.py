"""Shared branch-classification helpers for static parsers."""

from escapes.models.static.bus import ACBus

LTC_VOLTAGE_DIFFERENCE_THRESHOLD_KV = 5.0


def exceeds_ltc_voltage_difference_threshold(from_bus: ACBus, to_bus: ACBus) -> bool:
    """Return whether terminal nominal voltages differ by more than 5 kV."""
    from_base = from_bus.base_voltage_kv
    to_base = to_bus.base_voltage_kv
    return (
        from_base is not None
        and to_base is not None
        and abs(from_base - to_base) > LTC_VOLTAGE_DIFFERENCE_THRESHOLD_KV
    )
