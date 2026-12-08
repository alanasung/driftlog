"""Error of Lake Shore-style breakpoint tables against synthetic sensors with exact inverses.

Each table is interpolated as the instruments document it (linear in the curve's sensor units)
and compared with the closed-form curve it was sampled from, on a dense grid. Quantized tables
hold units at the format's setting resolution and temperatures to six significant digits.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from driftlog.lakeshore import FORMAT_LOG_OHM_PER_K, FORMAT_OHM_PER_K, Curve340
from driftlog.sim.cryosensor import (
    FloatArray,
    SyntheticNtcSensor,
    SyntheticPlatinumSensor,
    finite_max_abs,
    table_error_k,
)

NTC_RANGE_K = (4.0, 325.0)
NTC_BANDS_K = ((4.0, 20.0), (20.0, 100.0), (100.0, 325.0))
PLATINUM_RANGE_K = (75.0, 325.0)
BREAKPOINTS = (25, 50, 100, 200)
GRID_POINTS = 20001


def _row(
    curve: Curve340,
    temperature_k: FloatArray,
    resistance_ohm: FloatArray,
    bands: tuple[tuple[float, float], ...],
    quantized: bool,
) -> dict[str, Any]:
    error = table_error_k(curve, temperature_k, resistance_ohm)
    by_band = []
    for low, high in bands:
        inside = (temperature_k >= low) & (temperature_k <= high)
        by_band.append(finite_max_abs(error[inside]))
    return {
        "data_format": curve.data_format,
        "breakpoints": len(curve.units),
        "quantized": quantized,
        "max_abs_error_k_by_band": by_band,
        "max_relative_error": finite_max_abs(error / temperature_k),
        "uncovered_grid_points": int(np.count_nonzero(~np.isfinite(error))),
    }


def run_calibration_study() -> dict[str, Any]:
    ntc = SyntheticNtcSensor()
    t_ntc = np.geomspace(*NTC_RANGE_K, GRID_POINTS)
    r_ntc = ntc.resistance_ohm(t_ntc)
    ntc_rows = [
        _row(ntc.curve(n, *NTC_RANGE_K), t_ntc, r_ntc, NTC_BANDS_K, True) for n in BREAKPOINTS
    ]
    ntc_rows.append(
        _row(
            ntc.curve(100, *NTC_RANGE_K, FORMAT_LOG_OHM_PER_K, quantized=False),
            t_ntc, r_ntc, NTC_BANDS_K, False,
        )
    )
    ntc_rows.append(
        _row(ntc.curve(100, *NTC_RANGE_K, FORMAT_OHM_PER_K), t_ntc, r_ntc, NTC_BANDS_K, True)
    )

    platinum = SyntheticPlatinumSensor()
    t_pt = np.linspace(*PLATINUM_RANGE_K, GRID_POINTS)
    r_pt = platinum.resistance_ohm(t_pt)
    pt_rows = [
        _row(platinum.curve(n, *PLATINUM_RANGE_K), t_pt, r_pt, (PLATINUM_RANGE_K,), True)
        for n in BREAKPOINTS
    ]
    pt_rows.append(
        _row(
            platinum.curve(200, *PLATINUM_RANGE_K, quantized=False),
            t_pt, r_pt, (PLATINUM_RANGE_K,), False,
        )
    )
    return {
        "grid_points": GRID_POINTS,
        "ntc": {
            "r_inf_ohm": ntc.r_inf_ohm,
            "t0_k": ntc.t0_k,
            "exponent": ntc.exponent,
            "range_k": list(NTC_RANGE_K),
            "bands_k": [list(b) for b in NTC_BANDS_K],
            "rows": ntc_rows,
        },
        "platinum": {"range_k": list(PLATINUM_RANGE_K), "rows": pt_rows},
    }
