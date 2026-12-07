"""Mathematical verification tests for PK/PD insulin and carb curves."""

from __future__ import annotations

import math

from ml_research.pkpd import carb_curve_point, insulin_curve_point


def test_insulin_curve_integral_and_iob_consistency() -> None:
    """Verify activity integrates to 1.0 and matches 1 - IOB(t)."""
    dt = 0.5
    peak = 55.0
    dia = 360.0
    total_act = 0.0
    for k in range(int(dia / dt)):
        t = (k + 0.5) * dt
        iob, act = insulin_curve_point(t, peak_min=peak, dia_min=dia)
        total_act += act * dt
        assert 0.0 <= iob <= 1.0
        assert act >= 0.0
    assert math.isclose(total_act, 1.0, abs_tol=2e-3)

    # Check IOB(55m) == 1 - integral_0^55(activity)
    iob_55, _ = insulin_curve_point(55.0, peak_min=peak, dia_min=dia)
    absorbed_55 = sum(
        insulin_curve_point((k + 0.5) * dt, peak_min=peak, dia_min=dia)[1] * dt
        for k in range(int(55.0 / dt))
    )
    assert math.isclose(iob_55, 1.0 - absorbed_55, abs_tol=2e-3)


def test_carb_curve_integral_and_boundaries() -> None:
    """Verify triangle carb absorption curve integrates to 1.0."""
    dt = 0.5
    peak = 45.0
    dur = 180.0
    cob0, act0 = carb_curve_point(0.0, peak, dur)
    assert cob0 == 1.0 and act0 == 0.0
    cob_end, act_end = carb_curve_point(dur, peak, dur)
    assert cob_end == 0.0 and act_end == 0.0

    total = sum(
        carb_curve_point((k + 0.5) * dt, peak, dur)[1] * dt
        for k in range(int(dur / dt))
    )
    assert math.isclose(total, 1.0, abs_tol=2e-3)
