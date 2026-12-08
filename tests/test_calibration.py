from __future__ import annotations

import math

import numpy as np
import pytest

from driftlog.calibration import CallendarVanDusen, cvd_resistance


@pytest.mark.parametrize(
    ("celsius", "ohm"),
    [(-200.0, 18.52), (-100.0, 60.26), (0.0, 100.00), (100.0, 138.51), (400.0, 247.09)],
)
def test_forward_equation_matches_iec_60751_table(celsius: float, ohm: float) -> None:
    assert cvd_resistance(celsius) == pytest.approx(ohm, abs=0.01)


def test_inverse_round_trips_over_the_full_range() -> None:
    calibration = CallendarVanDusen()
    for celsius in np.linspace(-200.0, 850.0, 2101).tolist():
        recovered = calibration.to_celsius(cvd_resistance(celsius))
        assert recovered == pytest.approx(celsius, abs=1e-7)


def test_array_and_scalar_forward_agree_across_zero() -> None:
    temperatures = np.array([-50.0, -0.5, 0.0, 0.5, 50.0])
    expected = [cvd_resistance(t) for t in temperatures.tolist()]
    assert cvd_resistance(temperatures).tolist() == pytest.approx(expected)


def test_out_of_range_resistance_is_nan() -> None:
    calibration = CallendarVanDusen()
    assert math.isnan(calibration.to_kelvin(5.0))
    assert math.isnan(calibration.to_kelvin(500.0))
