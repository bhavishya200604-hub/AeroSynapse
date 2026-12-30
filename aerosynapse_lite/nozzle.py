"""Gas through a nozzle without losses: the area rule for Mach number."""

from __future__ import annotations

import math


def area_ratio(mach: float, gamma: float = 1.4) -> float:
    """Area divided by the throat area at which the gas moves at this Mach number."""
    if mach <= 0:
        raise ValueError("the Mach number must be above zero")
    base = 2.0 / (gamma + 1.0) * (1.0 + 0.5 * (gamma - 1.0) * mach**2)
    return base ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))) / mach


def mach_number(ratio: float, *, supersonic: bool, gamma: float = 1.4) -> float:
    """Mach number at this area ratio. Every ratio above 1 has one slow and one fast answer."""
    if ratio < 1:
        raise ValueError("no steady flow passes an area smaller than the throat")
    if ratio == 1:
        return 1.0
    low, high = (1.0, 2.0) if supersonic else (1e-12, 1.0)
    while supersonic and area_ratio(high, gamma) < ratio:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if (area_ratio(middle, gamma) < ratio) == supersonic:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def pressure_ratio(mach: float, gamma: float = 1.4) -> float:
    """Static pressure divided by the pressure in the chamber."""
    return float((1.0 + 0.5 * (gamma - 1.0) * mach**2) ** (-gamma / (gamma - 1.0)))
