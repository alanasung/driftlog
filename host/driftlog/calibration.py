"""Resistance to temperature conversion.

Any object with a ``to_kelvin(resistance_ohm)`` method can serve as a calibration, so a sensor
with an individual calibration curve plugs in the same way as an IEC 60751 Pt100.
"""

from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Protocol, overload

import numpy as np
from numpy.typing import NDArray

KELVIN_OFFSET = 273.15

# IEC 60751 coefficients for a platinum sensor with alpha = 0.00385.
CVD_A = 3.9083e-3
CVD_B = -5.775e-7
CVD_C = -4.183e-12
CVD_MIN_C = -200.0
CVD_MAX_C = 850.0

FloatArray = NDArray[np.float64]


class Calibration(Protocol):
    def to_kelvin(self, resistance_ohm: float) -> float:
        """Returns NaN when the resistance is outside the calibrated range."""
        ...


@overload
def cvd_resistance(temperature_c: float, r0_ohm: float = 100.0) -> float: ...
@overload
def cvd_resistance(temperature_c: FloatArray, r0_ohm: float = 100.0) -> FloatArray: ...
def cvd_resistance(
    temperature_c: float | FloatArray, r0_ohm: float = 100.0
) -> float | FloatArray:
    """Callendar-Van Dusen forward equation. The C term applies only below 0 degC."""
    t = temperature_c
    quadratic = 1.0 + CVD_A * t + CVD_B * t * t
    cubic = CVD_C * (t - 100.0) * t * t * t
    if isinstance(t, np.ndarray):
        return r0_ohm * (quadratic + np.where(t < 0.0, cubic, 0.0))
    return float(r0_ohm * (quadratic + (cubic if t < 0.0 else 0.0)))


class CallendarVanDusen:
    """Inverts the Callendar-Van Dusen equation for a platinum RTD."""

    def __init__(self, r0_ohm: float = 100.0) -> None:
        self.r0_ohm = r0_ohm
        self._r_min = cvd_resistance(CVD_MIN_C, r0_ohm)
        self._r_max = cvd_resistance(CVD_MAX_C, r0_ohm)

    def to_celsius(self, resistance_ohm: float) -> float:
        if not self._r_min <= resistance_ohm <= self._r_max:
            return math.nan
        # Exact above 0 degC, and the starting point for Newton iteration below it.
        discriminant = CVD_A * CVD_A - 4.0 * CVD_B * (1.0 - resistance_ohm / self.r0_ohm)
        t = (-CVD_A + math.sqrt(discriminant)) / (2.0 * CVD_B)
        if resistance_ohm >= self.r0_ohm:
            return t
        for _ in range(8):
            residual = cvd_resistance(t, self.r0_ohm) - resistance_ohm
            slope = self.r0_ohm * (
                CVD_A
                + 2.0 * CVD_B * t
                + CVD_C * (4.0 * t * t * t - 300.0 * t * t)
            )
            step = residual / slope
            t -= step
            if abs(step) < 1e-10:
                break
        return t

    def to_kelvin(self, resistance_ohm: float) -> float:
        return self.to_celsius(resistance_ohm) + KELVIN_OFFSET


class TableCalibration:
    """Piecewise-linear interpolation of log(T) against log(R).

    Cryogenic resistors span decades of resistance, and their curves are far closer to straight
    lines in log-log coordinates, so that is where the interpolation happens.
    """

    def __init__(self, points: list[tuple[float, float]]) -> None:
        if len(points) < 2:
            raise ValueError("a calibration table needs at least two points")
        if any(r <= 0.0 or t <= 0.0 for r, t in points):
            raise ValueError("resistance and temperature must be positive")
        ordered = sorted(points)
        self._log_r = [math.log(r) for r, _ in ordered]
        self._log_t = [math.log(t) for _, t in ordered]
        if any(a == b for a, b in zip(self._log_r, self._log_r[1:], strict=False)):
            raise ValueError("duplicate resistance in calibration table")
        steps = [b - a for a, b in zip(self._log_t, self._log_t[1:], strict=False)]
        if not (all(s > 0.0 for s in steps) or all(s < 0.0 for s in steps)):
            raise ValueError("calibration table is not monotonic")

    def to_kelvin(self, resistance_ohm: float) -> float:
        if resistance_ohm <= 0.0:
            return math.nan
        x = math.log(resistance_ohm)
        if not self._log_r[0] <= x <= self._log_r[-1]:
            return math.nan
        upper = min(bisect.bisect_right(self._log_r, x), len(self._log_r) - 1)
        lower = upper - 1
        fraction = (x - self._log_r[lower]) / (self._log_r[upper] - self._log_r[lower])
        return math.exp(self._log_t[lower] + fraction * (self._log_t[upper] - self._log_t[lower]))


def load_curve_340(path: Path) -> TableCalibration:
    """Reads a breakpoint file in the layout of a Lake Shore .340 curve.

    Supports data format 3 (ohm/K) and 4 (log10 ohm/K). The parser was written from the
    documented layout and has only been run against synthetic files.
    """
    data_format: int | None = None
    points: list[tuple[float, float]] = []
    for line in path.read_text().splitlines():
        if line.lower().startswith("data format"):
            data_format = int(line.split(":", 1)[1].split()[0])
            continue
        fields = line.split()
        if len(fields) != 3 or not fields[0].isdigit():
            continue
        units, kelvin = float(fields[1]), float(fields[2])
        points.append((10.0**units if data_format == 4 else units, kelvin))
    if data_format not in (3, 4):
        raise ValueError(f"unsupported or missing data format: {data_format}")
    return TableCalibration(points)
