"""Online detection of slow divergence between a sensor and a co-located reference sensor.

Detectors see the residual r = T_sensor - T_reference. Laboratory temperature changes appear in
both sensors and largely cancel, leaving calibration drift plus a small correlated disturbance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class Alarm:
    t_s: float
    statistic: float
    direction: int
    onset_estimate_s: float | None = None


class DriftDetector(Protocol):
    max_statistic: float
    alarm: Alarm | None

    def update(self, t_s: float, residual_k: float) -> Alarm | None:
        """Consumes one residual and returns an Alarm the first time the detector fires."""
        ...


@dataclass(frozen=True, slots=True)
class BlockConfig:
    block_s: float = 360.0
    min_samples: int = 18
    train_s: float = 12.0 * 3600.0


@dataclass(frozen=True, slots=True)
class Baseline:
    mean: float
    sigma_long_run: float
    lag1_autocorrelation: float


def estimate_baseline(block_means: list[float]) -> Baseline:
    """Robust location and long-run scale of the block means.

    Block means remain autocorrelated when the disturbance outlasts a block. A CUSUM accumulates
    its input, so its false-alarm behaviour depends on the variance of the sum: the long-run
    variance sigma^2 (1 + phi) / (1 - phi) under an AR(1) approximation, not sigma^2.
    """
    values = np.asarray(block_means, dtype=np.float64)
    center = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - center)))
    deviations = values - float(values.mean())
    denominator = float(np.dot(deviations, deviations))
    phi = float(np.dot(deviations[:-1], deviations[1:])) / denominator if denominator > 0 else 0.0
    phi = min(max(phi, 0.0), 0.95)
    sigma_long_run = sigma * math.sqrt((1.0 + phi) / (1.0 - phi))
    return Baseline(center, max(sigma_long_run, 1e-9), phi)


@dataclass(slots=True)
class _BlockAverager:
    config: BlockConfig
    _index: int | None = None
    _total: float = 0.0
    _count: int = 0

    def update(self, t_s: float, value: float) -> tuple[float, float] | None:
        """Returns (block end time, mean) when a sample closes a sufficiently full block."""
        index = math.floor(t_s / self.config.block_s)
        finished: tuple[float, float] | None = None
        if self._index is not None and index != self._index:
            if self._count >= self.config.min_samples:
                finished = ((self._index + 1) * self.config.block_s, self._total / self._count)
            self._total = 0.0
            self._count = 0
        self._index = index
        self._total += value
        self._count += 1
        return finished


@dataclass(slots=True)
class BlockTrainer:
    """Learns the residual offset during training, then standardizes later block means.

    With `fixed_scale_k` set, only the offset is learned per run. Twelve hours cannot reveal a
    disturbance with a multi-hour correlation time or a daily period, so a per-run scale estimate
    is unreliable; the fixed scale comes from drift-free calibration runs instead.
    """

    config: BlockConfig
    fixed_scale_k: float | None = None
    averager: _BlockAverager = field(init=False)
    baseline: Baseline | None = None
    _start_s: float | None = None
    _training: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.averager = _BlockAverager(self.config)

    def update(self, t_s: float, residual_k: float) -> tuple[float, float] | None:
        """Returns (block end time, standardized block mean) once training has finished."""
        if self._start_s is None:
            self._start_s = t_s
        block = self.averager.update(t_s, residual_k)
        if block is None:
            return None
        end_s, mean = block
        if self.baseline is None:
            self._training.append(mean)
            if end_s - self._start_s >= self.config.train_s and len(self._training) >= 8:
                self.baseline = estimate_baseline(self._training)
            return None
        scale = self.fixed_scale_k or self.baseline.sigma_long_run
        return end_s, (mean - self.baseline.mean) / scale


class CusumDetector:
    """Two-sided CUSUM on standardized block means.

    The reference value k = 0.5 tunes the detector for a sustained shift of one long-run standard
    deviation. The threshold h comes from calibration runs that contain no drift.
    """

    def __init__(
        self,
        threshold: float,
        reference_k: float = 0.5,
        config: BlockConfig | None = None,
        fixed_scale_k: float | None = None,
    ) -> None:
        self.threshold = threshold
        self.reference_k = reference_k
        self.max_statistic = 0.0
        self.alarm: Alarm | None = None
        self._trainer = BlockTrainer(config or BlockConfig(), fixed_scale_k)
        self._upper = 0.0
        self._lower = 0.0
        self._upper_zero_s = 0.0
        self._lower_zero_s = 0.0

    def update(self, t_s: float, residual_k: float) -> Alarm | None:
        standardized = self._trainer.update(t_s, residual_k)
        if standardized is None:
            return None
        end_s, z = standardized

        self._upper = max(0.0, self._upper + z - self.reference_k)
        self._lower = max(0.0, self._lower - z - self.reference_k)
        if self._upper == 0.0:
            self._upper_zero_s = end_s
        if self._lower == 0.0:
            self._lower_zero_s = end_s

        statistic = max(self._upper, self._lower)
        self.max_statistic = max(self.max_statistic, statistic)
        if self.alarm is None and statistic > self.threshold:
            rising = self._upper >= self._lower
            self.alarm = Alarm(
                t_s=end_s,
                statistic=statistic,
                direction=1 if rising else -1,
                onset_estimate_s=self._upper_zero_s if rising else self._lower_zero_s,
            )
            return self.alarm
        return None

    @property
    def statistic(self) -> float:
        return max(self._upper, self._lower)

    @property
    def baseline(self) -> Baseline | None:
        return self._trainer.baseline


class BlockThresholdDetector:
    """Fixed threshold on the same standardized block means the CUSUM sees."""

    def __init__(
        self,
        threshold: float,
        config: BlockConfig | None = None,
        fixed_scale_k: float | None = None,
    ) -> None:
        self.threshold = threshold
        self.max_statistic = 0.0
        self.alarm: Alarm | None = None
        self._trainer = BlockTrainer(config or BlockConfig(), fixed_scale_k)

    def update(self, t_s: float, residual_k: float) -> Alarm | None:
        standardized = self._trainer.update(t_s, residual_k)
        if standardized is None:
            return None
        end_s, z = standardized
        statistic = abs(z)
        self.max_statistic = max(self.max_statistic, statistic)
        if self.alarm is None and statistic > self.threshold:
            self.alarm = Alarm(end_s, statistic, 1 if z > 0 else -1)
            return self.alarm
        return None


class RawThresholdDetector:
    """The naive monitor: alarm when a single residual leaves a fixed band around its baseline."""

    def __init__(self, threshold_k: float, train_s: float = BlockConfig().train_s) -> None:
        self.threshold = threshold_k
        self.train_s = train_s
        self.max_statistic = 0.0
        self.alarm: Alarm | None = None
        self._start_s: float | None = None
        self._training: list[float] = []
        self._center: float | None = None

    def update(self, t_s: float, residual_k: float) -> Alarm | None:
        if self._start_s is None:
            self._start_s = t_s
        if self._center is None:
            self._training.append(residual_k)
            if t_s - self._start_s >= self.train_s:
                self._center = float(np.median(self._training))
                self._training.clear()
            return None
        deviation = residual_k - self._center
        statistic = abs(deviation)
        self.max_statistic = max(self.max_statistic, statistic)
        if self.alarm is None and statistic > self.threshold:
            self.alarm = Alarm(t_s, statistic, 1 if deviation > 0 else -1)
            return self.alarm
        return None
