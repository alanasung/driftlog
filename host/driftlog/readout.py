"""Plain-text instrument panel for a running monitor."""

from __future__ import annotations

import math
from collections import deque

from driftlog.calibration import KELVIN_OFFSET
from driftlog.decoder import DecoderStats
from driftlog.drift import CusumDetector
from driftlog.humidity import dew_point_celsius
from driftlog.pipeline import ProcessedSample

_TREND_LEVELS = " .:-=+*#"
_BAR_WIDTH = 30
TREND_POINTS = 60


def _format_celsius(kelvin: float) -> str:
    return "   fault" if math.isnan(kelvin) else f"{kelvin - KELVIN_OFFSET:8.3f}"


def _format_ohm(ohm: float) -> str:
    return "   fault" if math.isnan(ohm) else f"{ohm:8.3f}"


def trend_line(values: deque[float] | list[float]) -> str:
    finite = [v for v in values if not math.isnan(v)]
    if not finite:
        return ""
    low, high = min(finite), max(finite)
    span = high - low
    last = len(_TREND_LEVELS) - 1
    return "".join(
        " " if math.isnan(v) else _TREND_LEVELS[round((v - low) / span * last) if span else 0]
        for v in values
    )


def _format_air(sample: ProcessedSample) -> str:
    if math.isnan(sample.relative_humidity_percent):
        return f"humidity fault (status {sample.frame.humidity.status})"
    celsius = sample.air_temperature_k - KELVIN_OFFSET
    dew_point = dew_point_celsius(celsius, sample.relative_humidity_percent)
    return (
        f"RH {sample.relative_humidity_percent:6.2f} %   T {celsius:7.2f} degC   "
        f"dew point {dew_point:6.2f} degC"
    )


def _detector_state(detector: CusumDetector) -> str:
    if detector.alarm is not None:
        onset = detector.alarm.onset_estimate_s
        onset_text = "unknown" if onset is None else f"{onset / 3600.0:.1f} h"
        return f"ALARM at {detector.alarm.t_s / 3600.0:.1f} h, onset estimate {onset_text}"
    return "training" if detector.baseline is None else "armed"


def render_panel(
    sample: ProcessedSample,
    stats: DecoderStats,
    detector: CusumDetector,
    trend: deque[float],
) -> str:
    frames_seen = stats.frames_accepted + stats.frames_missing
    loss = stats.frames_missing / frames_seen * 100.0 if frames_seen else 0.0
    filled = 0
    if detector.threshold > 0 and math.isfinite(detector.threshold):
        filled = min(_BAR_WIDTH, round(detector.statistic / detector.threshold * _BAR_WIDTH))
    bar = "#" * filled + "-" * (_BAR_WIDTH - filled)

    lines = [
        f"driftlog  t = {sample.frame.t_us / 3.6e9:7.2f} h   seq {sample.frame.seq}",
        "",
        "channel        R (ohm)     T (degC)",
        f"sensor        {_format_ohm(sample.resistances_ohm[0])}"
        f"     {_format_celsius(sample.temperatures_k[0])}",
        f"reference     {_format_ohm(sample.resistances_ohm[1])}"
        f"     {_format_celsius(sample.temperatures_k[1])}",
        f"air           {_format_air(sample)}",
        "",
        f"residual      {sample.residual_k * 1e3:8.2f} mK",
        f"trend         [{trend_line(trend):<{TREND_POINTS}}]",
        f"cusum         [{bar}] {detector.statistic:6.2f} / {detector.threshold:.2f}",
        f"detector      {_detector_state(detector)}",
        "",
        f"link          {stats.frames_accepted} frames, {stats.frames_missing} missing "
        f"({loss:.3f} %), {stats.corrupt_segments} corrupt segments, "
        f"{stats.restarts} restarts",
    ]
    return "\n".join(lines)
