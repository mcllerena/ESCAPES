"""Named tuple-like helper dataclasses for model fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class MinMax(Generic[T]):
    """Simple optional minimum/maximum pair for limits."""

    min: T | None = None
    max: T | None = None


@dataclass(slots=True)
class FromToToFrom:
    """Directional pair values for from->to and to->from quantities."""

    from_to: float
    to_from: float
