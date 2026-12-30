"""Steady heat carried by a stream: convection against conduction in one dimension.

The equation on 0 <= x <= 1 is

    Pe * dT/dx = d2T/dx2,    T(0) = 0,  T(1) = 1.

Pe, the Peclet number, says how strongly the stream carries the heat compared with
how fast the heat spreads. The exact answer is known, so the error can be measured.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def exact(x: Array, peclet: float) -> Array:
    """Exact temperature. Written so that it does not overflow at a high Peclet number."""
    if abs(peclet) < 1e-12:
        return np.asarray(x, dtype=float)
    if peclet < 0:
        return 1.0 - exact(1.0 - x, -peclet)
    return (np.exp(peclet * (x - 1.0)) - np.exp(-peclet)) / -np.expm1(-peclet)


def solve(cells: int, peclet: float) -> tuple[Array, Array]:
    """Finite volumes with central differences. Returns the cell centres and temperatures.

    Central differences wiggle when a cell is too long for the stream, so the function
    refuses a grid with Pe * dx > 2 and says how many cells are needed.
    """
    if cells < 2:
        raise ValueError("at least 2 cells are needed")
    dx = 1.0 / cells
    if abs(peclet) * dx > 2.0:
        raise ValueError(f"grid too coarse: use at least {int(np.ceil(abs(peclet) / 2))} cells")

    west = np.full(cells, 1.0 / dx + peclet / 2.0)
    east = np.full(cells, 1.0 / dx - peclet / 2.0)
    centre = west + east
    source = np.zeros(cells)

    # Half a cell lies between the first (last) centre and its wall.
    centre[0] = east[0] + 2.0 / dx + peclet
    centre[-1] = west[-1] + 2.0 / dx - peclet
    source[-1] = (2.0 / dx - peclet) * 1.0

    # Thomas algorithm for the three diagonals.
    c = np.zeros(cells)
    d = np.zeros(cells)
    c[0], d[0] = east[0] / centre[0], source[0] / centre[0]
    for i in range(1, cells):
        pivot = centre[i] - west[i] * c[i - 1]
        c[i] = east[i] / pivot
        d[i] = (source[i] + west[i] * d[i - 1]) / pivot
    temperature = np.empty(cells)
    temperature[-1] = d[-1]
    for i in range(cells - 2, -1, -1):
        temperature[i] = d[i] + c[i] * temperature[i + 1]
    return (np.arange(cells) + 0.5) * dx, temperature


def error(cells: int, peclet: float) -> float:
    """Root-mean-square error against the exact answer."""
    x, temperature = solve(cells, peclet)
    return float(np.sqrt(np.mean((temperature - exact(x, peclet)) ** 2)))


def observed_order(peclet: float, cells: int = 80) -> float:
    """Halve the cell size and see how fast the error falls. Theory says 2."""
    return float(np.log2(error(cells, peclet) / error(2 * cells, peclet)))
