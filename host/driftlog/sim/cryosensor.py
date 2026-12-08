"""Synthetic resistive sensors for exercising Lake Shore curve handling.

Neither curve below is a Lake Shore calibration or a fit to one.

`SyntheticNtcSensor` has the variable-range-hopping form ln(R / R_inf) = (T0 / T)^p, a common
qualitative description of zirconium oxynitride (Cernox-type) and germanium thin films. The
default constants are chosen only so that R runs from about 60 ohm at 300 K to about 6 kilohm
at 4 K, the same rough span as a Cernox-type sensor. Real sensors deviate from this
form and are always used with an individual calibration.

`SyntheticPlatinumSensor` is the IEC 60751 Callendar-Van Dusen curve, which is defined only
down to -200 degC (73.15 K). It is not valid below that, where platinum calibrations are
individual or follow ITS-90 reference functions.

Both have closed-form inverses, so the error of a breakpoint table can be measured exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from driftlog.calibration import CVD_MIN_C, KELVIN_OFFSET, CallendarVanDusen, cvd_resistance
from driftlog.lakeshore import (
    COEFFICIENT_NEGATIVE,
    COEFFICIENT_POSITIVE,
    FORMAT_LOG_OHM_PER_K,
    FORMAT_OHM_PER_K,
    Curve340,
    quantize,
)

FloatArray = NDArray[np.float64]
PLATINUM_MIN_K = CVD_MIN_C + KELVIN_OFFSET


@dataclass(frozen=True, slots=True)
class SyntheticNtcSensor:
    r_inf_ohm: float = 33.0
    t0_k: float = 108.0
    exponent: float = 0.5

    def resistance_ohm(self, kelvin: FloatArray) -> FloatArray:
        return self.r_inf_ohm * np.exp((self.t0_k / kelvin) ** self.exponent)

    def temperature_k(self, resistance_ohm: FloatArray) -> FloatArray:
        return self.t0_k / np.log(resistance_ohm / self.r_inf_ohm) ** (1.0 / self.exponent)

    def curve(
        self,
        breakpoints: int,
        t_min_k: float,
        t_max_k: float,
        data_format: int = FORMAT_LOG_OHM_PER_K,
        quantized: bool = True,
    ) -> Curve340:
        """Breakpoints spaced evenly in log T. Point 1 is the highest temperature, so the
        sensor units increase with point number."""
        kelvin = np.geomspace(t_max_k, t_min_k, breakpoints)
        resistance = self.resistance_ohm(kelvin)
        units = np.log10(resistance) if data_format == FORMAT_LOG_OHM_PER_K else resistance
        curve = Curve340(
            sensor_model="SYNTHETIC-NTC",
            serial_number=f"SIM-NTC-{breakpoints}",
            data_format=data_format,
            setpoint_limit_k=t_max_k,
            temperature_coefficient=COEFFICIENT_NEGATIVE,
            units=tuple(units.tolist()),
            kelvin=tuple(kelvin.tolist()),
        )
        return quantize(curve) if quantized else curve


@dataclass(frozen=True, slots=True)
class SyntheticPlatinumSensor:
    r0_ohm: float = 100.0

    def resistance_ohm(self, kelvin: FloatArray) -> FloatArray:
        if np.any(kelvin < PLATINUM_MIN_K):
            raise ValueError("the Callendar-Van Dusen curve is not defined below 73.15 K")
        return cvd_resistance(kelvin - KELVIN_OFFSET, self.r0_ohm)

    def temperature_k(self, resistance_ohm: FloatArray) -> FloatArray:
        inverse = CallendarVanDusen(self.r0_ohm)
        return np.array([inverse.to_kelvin(r) for r in resistance_ohm.tolist()])

    def curve(
        self, breakpoints: int, t_min_k: float, t_max_k: float, quantized: bool = True
    ) -> Curve340:
        """Format 3 table with breakpoints evenly spaced in T, lowest temperature first."""
        if t_min_k < PLATINUM_MIN_K:
            raise ValueError("the Callendar-Van Dusen curve is not defined below 73.15 K")
        kelvin = np.linspace(t_min_k, t_max_k, breakpoints)
        curve = Curve340(
            sensor_model="SYNTHETIC-PT100",
            serial_number=f"SIM-PT-{breakpoints}",
            data_format=FORMAT_OHM_PER_K,
            setpoint_limit_k=t_max_k,
            temperature_coefficient=COEFFICIENT_POSITIVE,
            units=tuple(self.resistance_ohm(kelvin).tolist()),
            kelvin=tuple(kelvin.tolist()),
        )
        return quantize(curve) if quantized else curve


def table_error_k(
    curve: Curve340,
    true_temperature_k: FloatArray,
    true_resistance_ohm: FloatArray,
) -> FloatArray:
    """Interpolated minus true temperature at each point of a dense grid."""
    interpolated = np.array([curve.to_kelvin(r) for r in true_resistance_ohm.tolist()])
    return interpolated - true_temperature_k


def finite_max_abs(values: FloatArray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan
