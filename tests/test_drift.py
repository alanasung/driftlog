from __future__ import annotations

import math

import numpy as np
import pytest

from driftlog.drift import (
    BlockConfig,
    BlockThresholdDetector,
    CusumDetector,
    RawThresholdDetector,
    estimate_baseline,
)

SCAN_S = 10.0
HOUR_SCANS = 360


def noise(hours: float, sigma_k: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, sigma_k, int(hours * HOUR_SCANS))


def replay(detector: CusumDetector | BlockThresholdDetector | RawThresholdDetector,
           series: np.ndarray) -> None:
    for index, value in enumerate(series.tolist()):
        detector.update(index * SCAN_S, value)


def test_baseline_inflates_scale_for_autocorrelated_blocks() -> None:
    rng = np.random.default_rng(3)
    phi = 0.8
    values = [0.0]
    for _ in range(4000):
        values.append(phi * values[-1] + float(rng.normal()))
    baseline = estimate_baseline(values)
    assert baseline.lag1_autocorrelation == pytest.approx(phi, abs=0.05)
    marginal = float(np.std(values))
    assert baseline.sigma_long_run == pytest.approx(marginal * math.sqrt(1.8 / 0.2), rel=0.15)


def test_baseline_is_robust_to_outliers() -> None:
    values = np.random.default_rng(4).normal(5.0, 1.0, 200).tolist()
    values[10] = 1e6
    assert estimate_baseline(values).mean == pytest.approx(5.0, abs=0.3)


def test_cusum_is_quiet_on_stationary_noise() -> None:
    detector = CusumDetector(threshold=8.0)
    replay(detector, noise(72.0, 1e-3, seed=11))
    assert detector.alarm is None
    assert 0.0 < detector.max_statistic < 8.0


def test_cusum_detects_a_ramp_and_estimates_its_onset() -> None:
    series = noise(72.0, 1e-3, seed=12)
    onset = 30 * HOUR_SCANS
    series[onset:] += np.arange(series.size - onset) * SCAN_S / 3600.0 * 2e-3
    detector = CusumDetector(threshold=8.0)
    replay(detector, series)

    assert detector.alarm is not None
    assert detector.alarm.direction == 1
    assert detector.alarm.t_s > onset * SCAN_S
    assert detector.alarm.onset_estimate_s is not None
    assert abs(detector.alarm.onset_estimate_s - onset * SCAN_S) < 4 * 3600.0


def test_cusum_reports_negative_drift_direction() -> None:
    series = noise(72.0, 1e-3, seed=13)
    onset = 30 * HOUR_SCANS
    series[onset:] -= np.arange(series.size - onset) * SCAN_S / 3600.0 * 2e-3
    detector = CusumDetector(threshold=8.0)
    replay(detector, series)
    assert detector.alarm is not None
    assert detector.alarm.direction == -1


def test_alarm_is_returned_exactly_once() -> None:
    series = noise(60.0, 1e-3, seed=14)
    series[20 * HOUR_SCANS:] += 0.05
    detector = CusumDetector(threshold=8.0)
    alarms = [
        alarm
        for index, value in enumerate(series.tolist())
        if (alarm := detector.update(index * SCAN_S, value)) is not None
    ]
    assert len(alarms) == 1


def test_fixed_scale_replaces_the_per_run_estimate() -> None:
    series = noise(40.0, 1e-3, seed=17)
    series[20 * HOUR_SCANS:] += 0.01
    narrow = BlockThresholdDetector(threshold=math.inf, fixed_scale_k=1e-3)
    wide = BlockThresholdDetector(threshold=math.inf, fixed_scale_k=1e-2)
    replay(narrow, series)
    replay(wide, series)
    assert narrow.max_statistic == pytest.approx(10.0 * wide.max_statistic)


def test_nothing_fires_during_training() -> None:
    series = noise(11.0, 1e-3, seed=15)
    series[HOUR_SCANS:] += 10.0
    for detector in (
        CusumDetector(threshold=0.1),
        BlockThresholdDetector(threshold=0.1),
        RawThresholdDetector(threshold_k=1e-6),
    ):
        replay(detector, series)
        assert detector.alarm is None


def test_sparse_blocks_are_skipped() -> None:
    config = BlockConfig(block_s=360.0, min_samples=18, train_s=3600.0)
    detector = CusumDetector(threshold=1e9, config=config)
    # Only every fourth scan arrives, so no block reaches the minimum sample count.
    for index in range(0, 5000, 4):
        detector.update(index * SCAN_S, 0.0)
    assert detector.baseline is None


def test_raw_threshold_fires_on_a_single_spike_but_block_mean_does_not() -> None:
    series = noise(40.0, 1e-3, seed=16)
    series[20 * HOUR_SCANS] += 0.02

    raw = RawThresholdDetector(threshold_k=0.01)
    replay(raw, series)
    assert raw.alarm is not None
    assert raw.alarm.t_s == pytest.approx(20 * 3600.0)

    block = BlockThresholdDetector(threshold=6.0)
    replay(block, series)
    assert block.alarm is None
