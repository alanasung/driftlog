from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from driftlog.calibration import (
    CallendarVanDusen,
    TableCalibration,
    cvd_resistance,
    load_curve_340,
)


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


def negative_tempco_points() -> list[tuple[float, float]]:
    # A synthetic power law, standing in for a cryogenic sensor's calibration.
    return [(1000.0 * (4.0 / t) ** 1.5, t) for t in (1.5, 4.0, 10.0, 40.0, 100.0, 300.0)]


def test_table_is_exact_on_a_power_law_between_breakpoints() -> None:
    table = TableCalibration(negative_tempco_points())
    resistance = 1000.0 * (4.0 / 20.0) ** 1.5
    assert table.to_kelvin(resistance) == pytest.approx(20.0, rel=1e-9)


def test_table_returns_nan_outside_calibrated_range() -> None:
    table = TableCalibration(negative_tempco_points())
    assert math.isnan(table.to_kelvin(1.0))
    assert math.isnan(table.to_kelvin(1e7))
    assert math.isnan(table.to_kelvin(-3.0))


def test_table_rejects_non_monotonic_curve() -> None:
    with pytest.raises(ValueError, match="monotonic"):
        TableCalibration([(1.0, 10.0), (2.0, 20.0), (3.0, 15.0)])


def test_curve_340_log_format(tmp_path: Path) -> None:
    lines = [
        "Sensor Model:   SYNTHETIC",
        "Serial Number:  0000",
        "Data Format:    4      (Log Ohms/Kelvin)",
        "SetPoint Limit: 300.0  (Kelvin)",
        "Number of Breakpoints:   6",
        "",
        "No.   Units      Temperature (K)",
        "",
    ]
    for number, (ohm, kelvin) in enumerate(negative_tempco_points(), start=1):
        lines.append(f"{number:3d}  {math.log10(ohm):.8f}  {kelvin:.3f}")
    path = tmp_path / "synthetic.340"
    path.write_text("\n".join(lines))

    table = load_curve_340(path)
    assert table.to_kelvin(1000.0) == pytest.approx(4.0, rel=1e-6)


def test_curve_340_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "bad.340"
    path.write_text("Data Format: 2 (Volts/Kelvin)\n1 1.0 300.0\n2 2.0 200.0\n")
    with pytest.raises(ValueError, match="data format"):
        load_curve_340(path)
