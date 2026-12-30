"""Ideal flow round a closed shape by the Hess-Smith panel method.

The outline is cut into straight panels. Each panel carries its own source strength and
all of them share one vortex strength. Two rules fix the unknowns: no air passes through
a panel, and the air leaves the trailing edge smoothly (the Kutta condition).

There is no friction in this model, so it gives lift and pressure but no drag.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Flow:
    """Result on the panels, for a unit chord and a unit stream."""

    x: Array
    y: Array
    pressure: Array
    lift: float


def naca4(code: str, panels: int = 160) -> Array:
    """Outline of a NACA four-digit aerofoil, from the trailing edge along the lower side."""
    if len(code) != 4 or not code.isdigit():
        raise ValueError("give four digits, for example '2412'")
    if panels < 8 or panels % 2:
        raise ValueError("panels must be an even number of at least 8")
    camber, place, thick = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    if thick == 0:
        raise ValueError("the aerofoil needs a thickness")

    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, panels // 2 + 1)))
    # The last coefficient closes the trailing edge.
    half = 5 * thick * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    line, slope = np.zeros_like(x), np.zeros_like(x)
    if camber and place:
        front = x < place
        for part, scale in ((front, place**2), (~front, (1 - place) ** 2)):
            slope[part] = 2 * camber / scale * (place - x[part])
        line[front] = camber / place**2 * (2 * place * x[front] - x[front] ** 2)
        back = ~front
        line[back] = camber / (1 - place) ** 2 * (1 - 2 * place + 2 * place * x[back] - x[back] ** 2)
    angle = np.arctan(slope)
    upper = np.column_stack((x - half * np.sin(angle), line + half * np.cos(angle)))
    lower = np.column_stack((x + half * np.sin(angle), line - half * np.cos(angle)))
    return np.vstack((lower[::-1], upper[1:]))


def cylinder(panels: int = 160) -> Array:
    """Outline of a circle with unit diameter, in the same direction as `naca4`."""
    turn = np.linspace(0.0, -2.0 * np.pi, panels + 1)
    return np.column_stack((0.5 + 0.5 * np.cos(turn), 0.5 * np.sin(turn)))


def solve(outline: Array, angle_deg: float = 0.0, *, lifting: bool = True) -> Flow:
    """Pressure on every panel and the lift coefficient.

    Set `lifting=False` for a body without a trailing edge, such as a cylinder.
    """
    start, end = outline[:-1], outline[1:]
    step = end - start
    length = np.hypot(step[:, 0], step[:, 1])
    if np.any(length == 0):
        raise ValueError("two neighbouring points are the same")
    cos, sin = step[:, 0] / length, step[:, 1] / length
    mid = 0.5 * (start + end)
    n = len(length)

    # Every middle point seen from every panel, in that panel's own axes.
    dx = mid[:, None, 0] - start[None, :, 0]
    dy = mid[:, None, 1] - start[None, :, 1]
    along = dx * cos + dy * sin
    above = -dx * sin + dy * cos
    np.fill_diagonal(above, 0.0)
    log = 0.5 * np.log((along**2 + above**2) / ((along - length) ** 2 + above**2))
    view = np.arctan2(above, along - length) - np.arctan2(above, along)
    np.fill_diagonal(log, 0.0)
    np.fill_diagonal(view, np.pi)

    # Velocity of a unit source panel; a vortex panel gives the same, turned by 90 degrees.
    u = (log * cos - view * sin) / (2 * np.pi)
    v = (log * sin + view * cos) / (2 * np.pi)
    normal = -u * sin[:, None] + v * cos[:, None]
    tangent = u * cos[:, None] + v * sin[:, None]

    a = np.radians(angle_deg)
    stream_normal = -np.cos(a) * sin + np.sin(a) * cos
    stream_tangent = np.cos(a) * cos + np.sin(a) * sin

    if lifting:
        matrix = np.zeros((n + 1, n + 1))
        matrix[:n, :n] = normal
        matrix[:n, n] = -tangent.sum(axis=1)
        matrix[n, :n] = tangent[0] + tangent[-1]
        matrix[n, n] = normal[0].sum() + normal[-1].sum()
        right = -np.append(stream_normal, stream_tangent[0] + stream_tangent[-1])
        *source, vortex = np.linalg.solve(matrix, right)
    else:
        source, vortex = np.linalg.solve(normal, -stream_normal), 0.0

    speed = tangent @ np.asarray(source) + vortex * normal.sum(axis=1) + stream_tangent
    pressure = 1.0 - speed**2
    # Pressure pushes along the inward normal; lift is the part across the stream.
    force_x = np.sum(pressure * length * sin)
    force_y = -np.sum(pressure * length * cos)
    lift = float(force_y * np.cos(a) - force_x * np.sin(a))
    return Flow(mid[:, 0], mid[:, 1], pressure, lift)
