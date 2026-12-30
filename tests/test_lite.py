"""Every solver is held against an answer that does not come from this code."""

import numpy as np
import pytest

from aerosynapse_lite import heat, nozzle, panel


@pytest.mark.parametrize("peclet", [-20.0, 0.0, 1.0, 10.0, 50.0])
def test_heat_matches_the_exact_answer(peclet):
    assert heat.error(400, peclet) < 1e-3


@pytest.mark.parametrize("peclet", [1.0, 10.0, 50.0])
def test_heat_error_falls_with_the_square_of_the_cell(peclet):
    assert heat.observed_order(peclet, 160) == pytest.approx(2.0, abs=0.05)


def test_heat_refuses_a_grid_that_would_wiggle():
    with pytest.raises(ValueError, match="at least 50 cells"):
        heat.solve(10, 100.0)


def test_cylinder_pressure_is_exact_theory():
    flow = panel.solve(panel.cylinder(200), lifting=False)
    sine_squared = flow.y**2 / ((flow.x - 0.5) ** 2 + flow.y**2)
    assert np.max(np.abs(flow.pressure - (1 - 4 * sine_squared))) < 2e-3
    assert abs(flow.lift) < 1e-9


def test_symmetric_aerofoil_has_no_lift_at_zero_angle():
    assert abs(panel.solve(panel.naca4("0012")).lift) < 1e-9


def test_thin_aerofoil_has_the_lift_slope_of_theory():
    # Thin-aerofoil theory: 2 pi per radian. A thickness of 1 % adds under 2 %.
    lift = panel.solve(panel.naca4("0001", 400), 1.0).lift
    assert lift / np.radians(1.0) == pytest.approx(2 * np.pi, rel=0.02)


def test_camber_lifts_at_zero_angle():
    # Thin-aerofoil theory gives 0.2278 for the NACA 24xx camber line at zero angle.
    assert panel.solve(panel.naca4("2404", 400)).lift == pytest.approx(0.2278, rel=0.05)


@pytest.mark.parametrize(("mach", "ratio"), [(0.5, 1.3398), (2.0, 1.6875), (3.0, 4.2346)])
def test_nozzle_matches_the_printed_tables(mach, ratio):
    # Isentropic flow tables for air, gamma = 1.4 (NACA Report 1135).
    assert nozzle.area_ratio(mach) == pytest.approx(ratio, abs=6e-5)
    assert nozzle.mach_number(ratio, supersonic=mach > 1) == pytest.approx(mach, abs=1e-3)


def test_nozzle_pressure_at_mach_two():
    assert nozzle.pressure_ratio(2.0) == pytest.approx(0.1278, abs=1e-4)


@pytest.mark.parametrize("bad", ["12", "24a2", "2400"])
def test_wrong_aerofoil_codes_are_refused(bad):
    with pytest.raises(ValueError):
        panel.naca4(bad)
