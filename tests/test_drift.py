from __future__ import annotations

import math

import numpy as np
import pytest

from driftlog.drift import (
    BlockConfig,
    BlockThresholdDetector,
    BlockTrainer,
    CusumDetector,
    RawThresholdDetector,
    estimate_baseline,
)

SCAN_S = 10.0
HOUR_SCANS = 360
BLOCK_SCANS = 36
ROOM_K = 295.0


def noise(hours: float, sigma_k: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, sigma_k, int(hours * HOUR_SCANS))


def replay(
    detector: CusumDetector | BlockThresholdDetector | RawThresholdDetector,
    series: np.ndarray,
    reference: np.ndarray | None = None,
) -> None:
    references = [ROOM_K] * series.size if reference is None else reference.tolist()
    for index, (value, room) in enumerate(zip(series.tolist(), references, strict=True)):
        detector.update(index * SCAN_S, value, room)


def daily_room(hours: float) -> np.ndarray:
    t_s = np.arange(int(hours * HOUR_SCANS)) * SCAN_S
    return ROOM_K + 1.5 * np.sin(2.0 * math.pi * t_s / 86400.0)


def ar1_blocks(hours: float, phi: float, sigma_k: float, seed: int) -> np.ndarray:
    """Per-scan series that is constant within each block and AR(1) from block to block."""
    rng = np.random.default_rng(seed)
    blocks = int(hours * HOUR_SCANS) // BLOCK_SCANS
    values = np.empty(blocks)
    state = 0.0
    for index in range(blocks):
        state = phi * state + float(rng.normal(0.0, sigma_k * math.sqrt(1.0 - phi * phi)))
        values[index] = state
    return np.repeat(values, BLOCK_SCANS)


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
        if (alarm := detector.update(index * SCAN_S, value, ROOM_K)) is not None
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
        detector.update(index * SCAN_S, 0.0, ROOM_K)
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


def test_baseline_recovers_the_lag_coefficient() -> None:
    rng = np.random.default_rng(5)
    rates = rng.normal(0.0, 1e-4, 300)
    means = 0.004 + 40.0 * rates + rng.normal(0.0, 1e-4, 300)
    baseline = estimate_baseline(means.tolist(), rates.tolist())
    assert baseline.lag_s == pytest.approx(40.0, rel=0.05)
    assert baseline.mean == pytest.approx(0.004, abs=5e-5)
    assert baseline.sigma == pytest.approx(1e-4, rel=0.2)


def test_lag_compensation_removes_a_daily_lag_mismatch() -> None:
    # The sensor lags the reference by 40 s, so r = -40 s * dT/dt, up to 4.4 mK on a 1.5 K day.
    room = daily_room(72.0)
    residual = -40.0 * np.gradient(room, SCAN_S) + noise(72.0, 1e-4, seed=18)
    compensated = BlockThresholdDetector(threshold=math.inf, fixed_scale_k=1e-3)
    plain = BlockThresholdDetector(
        threshold=math.inf, fixed_scale_k=1e-3, config=BlockConfig(compensate_lag=False)
    )
    replay(compensated, residual, room)
    replay(plain, residual, room)
    assert plain.max_statistic > 4.0
    assert compensated.max_statistic < 0.5


def test_trainer_skips_a_block_without_a_predecessor() -> None:
    config = BlockConfig(train_s=3600.0)
    trainer = BlockTrainer(config)
    returned = []
    for index in range(4 * HOUR_SCANS):
        if 2 * HOUR_SCANS <= index < 2 * HOUR_SCANS + BLOCK_SCANS:
            continue  # one whole block lost on the link
        block = trainer.update(index * SCAN_S, 0.0, ROOM_K)
        if block is not None:
            returned.append(block.index)
    gap = 2 * HOUR_SCANS // BLOCK_SCANS
    assert gap not in returned
    assert gap + 1 not in returned
    assert gap + 2 in returned


def test_prewhitening_quiets_the_cusum_on_correlated_blocks() -> None:
    phi = 0.8
    series = ar1_blocks(72.0, phi, 1e-3, seed=19)
    plain = CusumDetector(threshold=math.inf, fixed_scale_k=1e-3)
    whitened = CusumDetector(
        threshold=math.inf, fixed_scale_k=1e-3 * math.sqrt(1.0 - phi * phi), ar_coefficient=phi
    )
    replay(plain, series)
    replay(whitened, series)
    assert whitened.max_statistic < 10.0
    assert plain.max_statistic > 2.0 * whitened.max_statistic


def test_prewhitened_cusum_still_detects_a_ramp() -> None:
    phi = 0.8
    series = ar1_blocks(72.0, phi, 1e-3, seed=20)
    onset = 30 * HOUR_SCANS
    series[onset:] += np.arange(series.size - onset) * SCAN_S / 3600.0 * 2e-3
    detector = CusumDetector(
        threshold=10.0, fixed_scale_k=1e-3 * math.sqrt(1.0 - phi * phi), ar_coefficient=phi
    )
    replay(detector, series)
    assert detector.alarm is not None
    assert detector.alarm.direction == 1
    assert onset * SCAN_S < detector.alarm.t_s < onset * SCAN_S + 12 * 3600.0
