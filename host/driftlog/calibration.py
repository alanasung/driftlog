"""Resistance to temperature conversion.

Any object with a ``to_kelvin(resistance_ohm)`` method can serve as a calibration, so a sensor
with an individual calibration curve (``driftlog.lakeshore.Curve340``) plugs in the same way as an
IEC 60751 Pt100.
"""

from __future__ import annotations

import math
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
