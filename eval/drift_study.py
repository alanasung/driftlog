"""Drift detection delay and false alarms, measured through the complete simulated chain."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftlog.calibration import CallendarVanDusen
from driftlog.drift import (
    BlockConfig,
    BlockDeviation,
    BlockThresholdDetector,
    BlockTrainer,
    CusumDetector,
    DriftDetector,
    RawThresholdDetector,
)
from driftlog.pipeline import Monitor
from driftlog.sim.harness import run_firmware
from driftlog.sim.line import LineConfig, impair
from driftlog.sim.physics import Scenario, simulate
from stats import quantile, wilson_interval

RUN_HOURS = 72.0
ONSET_RANGE_H = (24.0, 36.0)
SCALE_RUNS = 150
CALIBRATION_RUNS = 1000
NULL_TEST_RUNS = 1000
RUNS_PER_CASE = 100
INDEPENDENT_RUNS = 4000
ALPHAS = (0.05, 0.01)
LINE = LineConfig(bit_error_rate=1e-5, dropout_rate_per_byte=2e-5, dropout_mean_bytes=1200.0)
DETECTORS = ("cusum", "block_threshold", "raw_threshold")

# Changed at each detector revision, so the reported test runs were never used in design.
_ROOT_SEED = 0x1A6C0
_CALIBRATION_STREAM = 0
_NULL_TEST_STREAM = 1
_FIRST_CASE_STREAM = 2
_SCALE_STREAM = 1000


@dataclass(frozen=True, slots=True)
class DriftCase:
    name: str
    rate_k_per_h: float = 0.0
    step_k: float = 0.0
    common_mode_rate_k_per_h: float = 0.0


CASES = (
    DriftCase("ramp_1_mK_per_h", rate_k_per_h=1e-3),
    DriftCase("ramp_2_mK_per_h", rate_k_per_h=2e-3),
    DriftCase("ramp_5_mK_per_h", rate_k_per_h=5e-3),
    DriftCase("ramp_10_mK_per_h", rate_k_per_h=10e-3),
    DriftCase("ramp_20_mK_per_h", rate_k_per_h=20e-3),
    DriftCase("step_20_mK", step_k=20e-3),
    DriftCase("common_mode_10_mK_per_h", common_mode_rate_k_per_h=10e-3),
)


@dataclass(frozen=True, slots=True)
class NoiseModel:
    """Pooled over drift-free scale runs: the block detectors' only learned constants."""

    scale_k: float
    ar_coefficient: float
    innovation_scale_k: float


def build_detector(name: str, threshold: float, noise: NoiseModel) -> DriftDetector:
    if name == "cusum":
        return CusumDetector(
            threshold,
            fixed_scale_k=noise.innovation_scale_k,
            ar_coefficient=noise.ar_coefficient,
        )
    if name == "block_threshold":
        return BlockThresholdDetector(threshold, fixed_scale_k=noise.scale_k)
    return RawThresholdDetector(threshold)


@dataclass(frozen=True, slots=True)
class ResidualSeries:
    times_s: list[float]
    residuals_k: list[float]
    references_k: list[float]
    onset_s: float


def residual_series(case: DriftCase | None, stream: int, seed: int) -> ResidualSeries:
    sequence = np.random.SeedSequence([_ROOT_SEED, stream, seed])
    physics_seed, line_seed, nuisance_seed = sequence.spawn(3)
    nuisance = np.random.default_rng(nuisance_seed)
    onset_s = float(nuisance.uniform(*ONSET_RANGE_H)) * 3600.0
    sign = 1 if nuisance.random() < 0.5 else -1

    scenario = Scenario(hours=RUN_HOURS)
    if case is not None:
        scenario = Scenario(
            hours=RUN_HOURS,
            drift_rate_k_per_h=sign * case.rate_k_per_h,
            step_k=sign * case.step_k,
            common_mode_rate_k_per_h=sign * case.common_mode_rate_k_per_h,
            onset_s=onset_s,
        )
    wire = run_firmware(simulate(scenario, physics_seed).stimulus)
    received = impair(wire, LINE, np.random.default_rng(line_seed))
    samples = Monitor([CallendarVanDusen(), CallendarVanDusen()]).feed(received)
    usable = [s for s in samples if not math.isnan(s.residual_k)]
    return ResidualSeries(
        [s.frame.t_us / 1e6 for s in usable],
        [s.residual_k for s in usable],
        [s.temperatures_k[1] for s in usable],
        onset_s,
    )


def replay(detector: DriftDetector, series: ResidualSeries) -> None:
    for t_s, residual, reference in zip(
        series.times_s, series.residuals_k, series.references_k, strict=True
    ):
        detector.update(t_s, residual, reference)


def block_deviations(series: ResidualSeries, config: BlockConfig) -> list[BlockDeviation]:
    trainer = BlockTrainer(config)
    blocks = (
        trainer.update(t, r, ref)
        for t, r, ref in zip(series.times_s, series.residuals_k, series.references_k, strict=True)
    )
    return [block for block in blocks if block is not None]


def scale_run(seed: int) -> tuple[list[BlockDeviation], list[BlockDeviation], float]:
    """Post-training block deviations of one drift-free run with and without lag compensation,
    and the lag coefficient learned in training."""
    series = residual_series(None, _SCALE_STREAM, seed)
    trainer = BlockTrainer(BlockConfig())
    compensated = []
    for t, r, ref in zip(series.times_s, series.residuals_k, series.references_k, strict=True):
        if (block := trainer.update(t, r, ref)) is not None:
            compensated.append(block)
    assert trainer.baseline is not None
    uncompensated = block_deviations(series, BlockConfig(compensate_lag=False))
    return compensated, uncompensated, trainer.baseline.lag_s


def consecutive_pairs(runs: list[list[BlockDeviation]]) -> tuple[np.ndarray, np.ndarray]:
    """(previous, current) deviations of every pair of adjacent blocks."""
    previous, current = [], []
    for run in runs:
        for before, after in itertools.pairwise(run):
            if after.index == before.index + 1:
                previous.append(before.deviation_k)
                current.append(after.deviation_k)
    return np.asarray(previous), np.asarray(current)


def fit_noise_model(runs: list[list[BlockDeviation]]) -> NoiseModel:
    """Pooled RMS scale, AR(1) coefficient and innovation scale of drift-free deviations."""
    scale_k = float(np.sqrt(np.mean(np.square([b.deviation_k for run in runs for b in run]))))
    previous, current = consecutive_pairs(runs)
    phi = float(np.dot(previous, current) / np.dot(previous, previous))
    innovation_scale_k = float(np.sqrt(np.mean(np.square(current - phi * previous))))
    return NoiseModel(scale_k, phi, innovation_scale_k)


def cusum_inputs(run: list[BlockDeviation], noise: NoiseModel) -> list[float]:
    """The standardized values the CUSUM accumulates for one run."""
    return [
        (after.deviation_k - noise.ar_coefficient * before.deviation_k) / noise.innovation_scale_k
        for before, after in itertools.pairwise(run)
        if after.index == before.index + 1
    ]


def independent_input_thresholds(blocks: int, runs: int, seed: int) -> dict[str, float]:
    """Thresholds the same CUSUM would need if its input were independent N(0, 1)."""
    rng = np.random.default_rng(seed)
    peaks = []
    for _ in range(runs):
        upper = lower = peak = 0.0
        for z in rng.standard_normal(blocks).tolist():
            upper = max(0.0, upper + z - 0.5)
            lower = max(0.0, lower - z - 0.5)
            peak = max(peak, upper, lower)
        peaks.append(peak)
    return {
        f"alpha_{alpha}": float(np.quantile(peaks, 1.0 - alpha, method="higher"))
        for alpha in ALPHAS
    }


def longest_excursion_hours(deviations: list[float], limit_k: float) -> float:
    """Longest same-sided stretch beyond `limit_k`, which is what a CUSUM accumulates."""
    longest = current = 0
    side = 0
    for deviation in deviations:
        now = 0 if abs(deviation) <= limit_k else (1 if deviation > 0 else -1)
        current = current + 1 if now != 0 and now == side else int(now != 0)
        side = now
        longest = max(longest, current)
    return longest * BlockConfig().block_s / 3600.0


def _lag_autocorrelation(runs: list[list[float]], lag: int) -> float:
    pairs = [(run[i], run[i + lag]) for run in runs for i in range(len(run) - lag)]
    before, after = np.asarray(pairs).T
    return float(np.corrcoef(before, after)[0, 1])


def calibration_run(job: tuple[int, NoiseModel]) -> dict[str, float]:
    """Largest statistic each detector reaches on a run that contains no drift."""
    seed, noise = job
    series = residual_series(None, _CALIBRATION_STREAM, seed)
    peaks = {}
    for name in DETECTORS:
        detector = build_detector(name, math.inf, noise)
        replay(detector, series)
        peaks[name] = detector.max_statistic
    return peaks


def evaluation_run(
    job: tuple[int, int, dict[str, dict[str, float]], NoiseModel],
) -> dict[str, Any]:
    stream, seed, thresholds, noise = job
    case = None if stream == _NULL_TEST_STREAM else CASES[stream - _FIRST_CASE_STREAM]
    series = residual_series(case, stream, seed)

    outcomes: dict[str, dict[str, dict[str, float | None]]] = {}
    for alpha_key, by_detector in thresholds.items():
        outcomes[alpha_key] = {}
        for name, threshold in by_detector.items():
            detector = build_detector(name, threshold, noise)
            replay(detector, series)
            alarm = detector.alarm
            outcomes[alpha_key][name] = {
                "alarm_s": alarm.t_s if alarm else None,
                "onset_estimate_s": alarm.onset_estimate_s if alarm else None,
            }
    return {"stream": stream, "onset_s": series.onset_s, "outcomes": outcomes}


def _summarize_null(runs: list[dict[str, Any]], alpha_key: str, name: str) -> dict[str, Any]:
    alarms = sum(1 for r in runs if r["outcomes"][alpha_key][name]["alarm_s"] is not None)
    low, high = wilson_interval(alarms, len(runs))
    return {
        "runs": len(runs),
        "false_alarm_runs": alarms,
        "false_alarm_rate": alarms / len(runs),
        "false_alarm_rate_ci95": [low, high],
    }


def _summarize_case(runs: list[dict[str, Any]], alpha_key: str, name: str) -> dict[str, Any]:
    delays_h: list[float] = []
    onset_errors_h: list[float] = []
    early = 0
    for run in runs:
        outcome = run["outcomes"][alpha_key][name]
        alarm_s = outcome["alarm_s"]
        if alarm_s is None:
            continue
        if alarm_s < run["onset_s"]:
            early += 1
            continue
        delays_h.append((alarm_s - run["onset_s"]) / 3600.0)
        if outcome["onset_estimate_s"] is not None:
            onset_errors_h.append(abs(outcome["onset_estimate_s"] - run["onset_s"]) / 3600.0)

    detected = len(delays_h)
    low, high = wilson_interval(detected, len(runs))
    # A miss counts as an infinite delay, so the median exists only if over half were detected.
    censored = sorted(delays_h) + [math.inf] * (len(runs) - detected)
    median = quantile(censored, 0.5) if detected * 2 > len(runs) else None
    return {
        "runs": len(runs),
        "detected": detected,
        "detection_rate": detected / len(runs),
        "detection_rate_ci95": [low, high],
        "alarms_before_onset": early,
        "missed": len(runs) - detected - early,
        "median_delay_h_counting_misses": median,
        "median_delay_h_detected_only": quantile(delays_h, 0.5) if delays_h else None,
        "p90_delay_h_detected_only": quantile(delays_h, 0.9) if delays_h else None,
        "median_onset_error_h": quantile(onset_errors_h, 0.5) if onset_errors_h else None,
    }


def run_drift_study(parallel_map: Callable[..., list[Any]]) -> dict[str, Any]:
    scale_series = parallel_map(scale_run, list(range(SCALE_RUNS)))
    compensated = [runs[0] for runs in scale_series]
    uncompensated = [runs[1] for runs in scale_series]
    noise = fit_noise_model(compensated)
    uncompensated_noise = fit_noise_model(uncompensated)
    inputs = [cusum_inputs(run, noise) for run in compensated]
    excursions = [longest_excursion_hours(run, 0.5) for run in inputs]
    independent = independent_input_thresholds(
        int(np.median([len(run) for run in inputs])), INDEPENDENT_RUNS, _ROOT_SEED
    )

    peaks = parallel_map(calibration_run, [(seed, noise) for seed in range(CALIBRATION_RUNS)])
    thresholds = {
        f"alpha_{alpha}": {
            name: float(np.quantile([p[name] for p in peaks], 1.0 - alpha, method="higher"))
            for name in DETECTORS
        }
        for alpha in ALPHAS
    }

    jobs = [(_NULL_TEST_STREAM, seed, thresholds, noise) for seed in range(NULL_TEST_RUNS)]
    for index in range(len(CASES)):
        stream = _FIRST_CASE_STREAM + index
        jobs += [(stream, seed, thresholds, noise) for seed in range(RUNS_PER_CASE)]
    results = parallel_map(evaluation_run, jobs)

    null_runs = [r for r in results if r["stream"] == _NULL_TEST_STREAM]
    null_summary = {
        key: {name: _summarize_null(null_runs, key, name) for name in DETECTORS}
        for key in thresholds
    }
    case_summary: dict[str, Any] = {}
    for index, case in enumerate(CASES):
        runs = [r for r in results if r["stream"] == _FIRST_CASE_STREAM + index]
        case_summary[case.name] = {
            key: {name: _summarize_case(runs, key, name) for name in DETECTORS}
            for key in thresholds
        }

    return {
        "run_hours": RUN_HOURS,
        "scan_period_s": Scenario().scan_period_s,
        "training_hours": 12.0,
        "onset_range_h": list(ONSET_RANGE_H),
        "line": {
            "bit_error_rate": LINE.bit_error_rate,
            "dropout_rate_per_byte": LINE.dropout_rate_per_byte,
            "dropout_mean_bytes": LINE.dropout_mean_bytes,
        },
        "scale_runs": SCALE_RUNS,
        "pooled_scale_k": noise.scale_k,
        "ar_coefficient": noise.ar_coefficient,
        "innovation_scale_k": noise.innovation_scale_k,
        "uncompensated_scale_k": uncompensated_noise.scale_k,
        "uncompensated_ar_coefficient": uncompensated_noise.ar_coefficient,
        "median_abs_lag_coefficient_s": quantile([abs(run[2]) for run in scale_series], 0.5),
        "cusum_input_lag1_autocorrelation": _lag_autocorrelation(inputs, 1),
        "cusum_input_lag10_autocorrelation": _lag_autocorrelation(inputs, 10),
        "independent_input_thresholds": independent,
        "median_longest_null_excursion_h": quantile(excursions, 0.5),
        "calibration_runs": CALIBRATION_RUNS,
        "thresholds": thresholds,
        "null_test": null_summary,
        "cases": case_summary,
    }
