from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from driftlog.calibration import Calibration
from driftlog.lakeshore import (
    COEFFICIENT_NEGATIVE,
    FORMAT_LOG_OHM_PER_K,
    FORMAT_OHM_PER_K,
    Curve340,
    CurveFormatError,
    format_340,
    parse_340,
    read_340,
)
from driftlog.sim.cryosensor import (
    PLATINUM_MIN_K,
    SyntheticNtcSensor,
    SyntheticPlatinumSensor,
    table_error_k,
)

# Written by hand in the documented layout, not copied from a Lake Shore file.
LOG_FORMAT_FILE = """\
Sensor Model:   SYNTHETIC
Serial Number:  0000
Data Format:    4      (Log Ohms/Kelvin)
SetPoint Limit: 300.0      (Kelvin)
Temperature coefficient:  1 (Negative)
Number of Breakpoints:   4

No.   Units      Temperature (K)

  1  1.80000       300.000
  2  2.00000       100.000
  3  3.00000       10.0000
  4  4.00000       2.00000
"""


def test_parses_header_and_breakpoints() -> None:
    curve = parse_340(LOG_FORMAT_FILE)
    assert curve.sensor_model == "SYNTHETIC"
    assert curve.serial_number == "0000"
    assert curve.data_format == FORMAT_LOG_OHM_PER_K
    assert curve.setpoint_limit_k == 300.0
    assert curve.temperature_coefficient == COEFFICIENT_NEGATIVE
    assert curve.units == (1.8, 2.0, 3.0, 4.0)
    assert curve.kelvin == (300.0, 100.0, 10.0, 2.0)


def test_interpolates_linearly_in_log_resistance() -> None:
    curve = parse_340(LOG_FORMAT_FILE)
    # Halfway between log10 R = 2 and 3 is R = 10^2.5, not R = 550 ohm.
    assert curve.to_kelvin(10.0**2.5) == pytest.approx(55.0)
    assert curve.to_kelvin(100.0) == pytest.approx(100.0)
    assert curve.to_kelvin(10.0**3.75) == pytest.approx(4.0)


def test_out_of_range_is_nan_not_extrapolated() -> None:
    curve = parse_340(LOG_FORMAT_FILE)
    for ohm in (10.0**1.79, 10.0**4.01, 0.0, -5.0):
        assert math.isnan(curve.to_kelvin(ohm))
    assert math.isnan(curve.to_ohm(1.0))
    assert math.isnan(curve.to_ohm(301.0))


def test_reads_from_disk_and_satisfies_the_calibration_protocol(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.340"
    path.write_text(LOG_FORMAT_FILE)
    calibration: Calibration = read_340(path)
    assert calibration.to_kelvin(1000.0) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("Data Format:    4      (Log", "Data Format:    2      (Log"), "resistive"),
        (("Number of Breakpoints:   4", "Number of Breakpoints:   5"), "declares"),
        (("  3  3.00000       10.0000", "  3  1.90000       10.0000"), "increase"),
        (("  3  3.00000       10.0000", "  3  3.00000       150.000"), "monotonic"),
        (("Temperature coefficient:  1", "Temperature coefficient:  2"), "monotonic"),
        (("  4  4.00000", "  5  4.00000"), "numbered"),
        (("SetPoint Limit: 300.0      (Kelvin)\n", ""), "header"),
        (("No.   Units", "garbage line"), "unrecognised"),
    ],
)
def test_rejects_malformed_files(change: tuple[str, str], message: str) -> None:
    text = LOG_FORMAT_FILE.replace(*change)
    assert text != LOG_FORMAT_FILE
    with pytest.raises(CurveFormatError, match=message):
        parse_340(text)


def test_breakpoint_count_limits() -> None:
    with pytest.raises(CurveFormatError, match="2 to 200"):
        Curve340("x", "x", FORMAT_OHM_PER_K, 300.0, 2, (100.0,), (273.0,))
    units = tuple(float(i) for i in range(1, 202))
    with pytest.raises(CurveFormatError, match="2 to 200"):
        Curve340("x", "x", FORMAT_OHM_PER_K, 300.0, 2, units, units)


@pytest.mark.parametrize(
    "curve",
    [
        SyntheticNtcSensor().curve(200, 4.0, 325.0),
        SyntheticNtcSensor().curve(50, 4.0, 325.0, data_format=FORMAT_OHM_PER_K),
        SyntheticPlatinumSensor().curve(100, 75.0, 325.0),
    ],
    ids=["ntc-log", "ntc-ohm", "platinum"],
)
def test_file_round_trip_is_exact_for_quantized_curves(curve: Curve340) -> None:
    text = format_340(curve)
    assert parse_340(text) == curve
    assert format_340(parse_340(text)) == text


@pytest.mark.parametrize(
    "curve",
    [SyntheticNtcSensor().curve(100, 4.0, 325.0), SyntheticPlatinumSensor().curve(50, 75.0, 325.0)],
    ids=["ntc", "platinum"],
)
def test_temperature_resistance_round_trip(curve: Curve340) -> None:
    low, high = sorted((curve.kelvin[0], curve.kelvin[-1]))
    for kelvin in np.linspace(low, high, 997).tolist():
        assert curve.to_kelvin(curve.to_ohm(kelvin)) == pytest.approx(kelvin, rel=1e-9)


def test_interpolated_curves_are_strictly_monotonic() -> None:
    ntc = SyntheticNtcSensor().curve(60, 4.0, 325.0)
    resistance = np.geomspace(10.0 ** ntc.units[0], 10.0 ** ntc.units[-1], 5001)
    assert np.all(np.diff([ntc.to_kelvin(r) for r in resistance.tolist()]) < 0.0)

    platinum = SyntheticPlatinumSensor().curve(60, 75.0, 325.0)
    resistance = np.linspace(platinum.units[0], platinum.units[-1], 5001)
    assert np.all(np.diff([platinum.to_kelvin(r) for r in resistance.tolist()]) > 0.0)


def test_synthetic_ntc_inverse_and_shape() -> None:
    sensor = SyntheticNtcSensor()
    kelvin = np.geomspace(1.5, 325.0, 101)
    assert sensor.temperature_k(sensor.resistance_ohm(kelvin)) == pytest.approx(kelvin)
    assert np.all(np.diff(sensor.resistance_ohm(kelvin)) < 0.0)


def test_breakpoints_are_exact_and_error_shrinks_with_density() -> None:
    sensor = SyntheticNtcSensor()
    kelvin = np.geomspace(5.0, 300.0, 2001)
    resistance = sensor.resistance_ohm(kelvin)
    errors = [
        float(np.nanmax(np.abs(table_error_k(sensor.curve(n, 4.0, 325.0), kelvin, resistance))))
        for n in (25, 50, 100)
    ]
    assert errors[0] > errors[1] > errors[2]
    # Halving the spacing of a piecewise-linear fit cuts the error about fourfold.
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.25)


def test_platinum_refuses_temperatures_below_its_defined_range() -> None:
    with pytest.raises(ValueError, match="73.15"):
        SyntheticPlatinumSensor().curve(10, 30.0, 300.0)
    with pytest.raises(ValueError, match="73.15"):
        SyntheticPlatinumSensor().resistance_ohm(np.array([PLATINUM_MIN_K - 1.0]))
