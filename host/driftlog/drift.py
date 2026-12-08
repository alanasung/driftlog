"""Online detection of slow divergence between a sensor and a co-located reference sensor.

Detectors see the residual r = T_sensor - T_reference. Laboratory temperature changes appear in
both sensors and largely cancel. Two things survive the subtraction and make the residual slow:

* Lag mismatch. Sensors with time constants tau_s and tau_r leave r ~ (tau_r - tau_s) dT/dt,
  which follows every change of room temperature, including the daily cycle. The block
  detectors learn the coefficient per run during training and subtract it.
* Slow real disturbances (gradients, airflow) that remain correlated over many blocks. The
  CUSUM removes their short-term memory with a fixed AR(1) prediction before accumulating.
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

    def update(
        self, t_s: float, residual_k: float, reference_temperature_k: float
    ) -> Alarm | None:
        """Consumes one residual and returns an Alarm the first time the detector fires."""
        ...


@dataclass(frozen=True, slots=True)
class BlockConfig:
    block_s: float = 360.0
    min_samples: int = 18
    train_s: float = 12.0 * 3600.0
    compensate_lag: bool = True


@dataclass(frozen=True, slots=True)
class Baseline:
    mean: float
    lag_s: float
    sigma: float
    sigma_long_run: float
    lag1_autocorrelation: float


def estimate_baseline(
    block_means: list[float], reference_rates_k_per_s: list[float] | None = None
) -> Baseline:
    """Offset, lag coefficient and scales of the training block means.

    With reference rates given, the lag coefficient is the least-squares slope of the block
    means on the reference temperature's rate of change, and everything after it is computed
    on the compensated means. Location and scale are robust (median, MAD).

    Block means remain autocorrelated when the disturbance outlasts a block. A CUSUM accumulates
    its input, so its false-alarm behaviour depends on the variance of the sum: the long-run
    variance sigma^2 (1 + phi) / (1 - phi) under an AR(1) approximation, not sigma^2.
    """
    values = np.asarray(block_means, dtype=np.float64)
    lag_s = 0.0
    if reference_rates_k_per_s is not None:
        rates = np.asarray(reference_rates_k_per_s, dtype=np.float64)
        centered = rates - rates.mean()
        spread = float(np.dot(centered, centered))
        if spread > 0:
            lag_s = float(np.dot(centered, values - values.mean())) / spread
        values = values - lag_s * rates
    center = float(np.median(values))
    sigma = max(1.4826 * float(np.median(np.abs(values - center))), 1e-9)
    deviations = values - float(values.mean())
    denominator = float(np.dot(deviations, deviations))
    phi = float(np.dot(deviations[:-1], deviations[1:])) / denominator if denominator > 0 else 0.0
    phi = min(max(phi, 0.0), 0.95)
    sigma_long_run = sigma * math.sqrt((1.0 + phi) / (1.0 - phi))
    return Baseline(center, lag_s, sigma, sigma_long_run, phi)


@dataclass(frozen=True, slots=True)
class _Block:
    index: int
    end_s: float
    residual_k: float
    reference_k: float


@dataclass(slots=True)
class _BlockAverager:
    config: BlockConfig
    _index: int | None = None
    _residual_total: float = 0.0
    _reference_total: float = 0.0
    _count: int = 0

    def update(self, t_s: float, residual_k: float, reference_k: float) -> _Block | None:
        """Returns the previous block when a sample closes it with enough samples inside."""
        index = math.floor(t_s / self.config.block_s)
        finished: _Block | None = None
        if self._index is not None and index != self._index:
            if self._count >= self.config.min_samples:
                finished = _Block(
                    self._index,
                    (self._index + 1) * self.config.block_s,
                    self._residual_total / self._count,
                    self._reference_total / self._count,
                )
            self._residual_total = 0.0
            self._reference_total = 0.0
            self._count = 0
        self._index = index
        self._residual_total += residual_k
        self._reference_total += reference_k
        self._count += 1
        return finished


@dataclass(frozen=True, slots=True)
class BlockDeviation:
    index: int
    end_s: float
    deviation_k: float


@dataclass(slots=True)
class BlockTrainer:
    """Learns the residual offset and lag coefficient during training, then reports deviations.

    The lag regressor is the reference temperature's rate of change between consecutive block
    means, so it uses only past data. A block whose predecessor is missing has no rate; with
    lag compensation on it is skipped.
    """

    config: BlockConfig
    averager: _BlockAverager = field(init=False)
    baseline: Baseline | None = None
    _start_s: float | None = None
    _previous: _Block | None = None
    _training_means: list[float] = field(default_factory=list)
    _training_rates: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.averager = _BlockAverager(self.config)

    def _rate(self, block: _Block) -> float | None:
        previous, self._previous = self._previous, block
        if previous is None or previous.index != block.index - 1:
            return None
        return (block.reference_k - previous.reference_k) / self.config.block_s

    def update(
        self, t_s: float, residual_k: float, reference_temperature_k: float
    ) -> BlockDeviation | None:
        """Returns the compensated deviation of each block that closes after training."""
        if self._start_s is None:
            self._start_s = t_s
        block = self.averager.update(t_s, residual_k, reference_temperature_k)
        if block is None:
            return None
        rate = self._rate(block)
        compensate = self.config.compensate_lag
        if compensate and rate is None:
            return None

        if self.baseline is None:
            self._training_means.append(block.residual_k)
            self._training_rates.append(rate or 0.0)
            trained_s = block.end_s - self._start_s
            if trained_s >= self.config.train_s and len(self._training_means) >= 8:
                self.baseline = estimate_baseline(
                    self._training_means, self._training_rates if compensate else None
                )
            return None
        lag_term = self.baseline.lag_s * rate if compensate and rate is not None else 0.0
        return BlockDeviation(
            block.index, block.end_s, block.residual_k - self.baseline.mean - lag_term
        )


class CusumDetector:
    """Two-sided CUSUM on standardized one-step prediction errors of the block deviations.

    With `ar_coefficient` phi > 0 the input is e_b = d_b - phi d_(b-1), which removes the
    short-term memory of the deviations so that the CUSUM's independence assumption holds more
    nearly. `fixed_scale_k` is then the standard deviation of e_b. With phi = 0 the input is d_b
    itself. Without a fixed scale, the scale comes from the training window.

    The reference value k = 0.5 tunes the detector for a sustained shift of half a scale unit
    per block. The threshold h comes from calibration runs that contain no drift.
    """

    def __init__(
        self,
        threshold: float,
        reference_k: float = 0.5,
        config: BlockConfig | None = None,
        fixed_scale_k: float | None = None,
        ar_coefficient: float = 0.0,
    ) -> None:
        self.threshold = threshold
        self.reference_k = reference_k
        self.ar_coefficient = ar_coefficient
        self.max_statistic = 0.0
        self.alarm: Alarm | None = None
        self._fixed_scale_k = fixed_scale_k
        self._trainer = BlockTrainer(config or BlockConfig())
        self._previous: BlockDeviation | None = None
        self._upper = 0.0
        self._lower = 0.0
        self._upper_zero_s = 0.0
        self._lower_zero_s = 0.0

    def _scale(self, baseline: Baseline) -> float:
        if self._fixed_scale_k is not None:
            return self._fixed_scale_k
        if self.ar_coefficient > 0.0:
            return baseline.sigma * math.sqrt(1.0 - self.ar_coefficient**2)
        return baseline.sigma_long_run

    def update(
        self, t_s: float, residual_k: float, reference_temperature_k: float
    ) -> Alarm | None:
        block = self._trainer.update(t_s, residual_k, reference_temperature_k)
        if block is None:
            return None
        previous, self._previous = self._previous, block
        innovation = block.deviation_k
        if self.ar_coefficient > 0.0:
            if previous is None or previous.index != block.index - 1:
                return None
            innovation -= self.ar_coefficient * previous.deviation_k
        assert self._trainer.baseline is not None
        z = innovation / self._scale(self._trainer.baseline)
        end_s = block.end_s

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
    """Fixed threshold on the same lag-compensated block deviations the CUSUM sees."""

    def __init__(
        self,
        threshold: float,
        config: BlockConfig | None = None,
        fixed_scale_k: float | None = None,
    ) -> None:
        self.threshold = threshold
        self.statistic = 0.0
        self.max_statistic = 0.0
        self.alarm: Alarm | None = None
        self._fixed_scale_k = fixed_scale_k
        self._trainer = BlockTrainer(config or BlockConfig())

    @property
    def baseline(self) -> Baseline | None:
        return self._trainer.baseline

    def update(
        self, t_s: float, residual_k: float, reference_temperature_k: float
    ) -> Alarm | None:
        block = self._trainer.update(t_s, residual_k, reference_temperature_k)
        if block is None:
            return None
        assert self._trainer.baseline is not None
        scale = self._fixed_scale_k or self._trainer.baseline.sigma_long_run
        z = block.deviation_k / scale
        statistic = self.statistic = abs(z)
        self.max_statistic = max(self.max_statistic, statistic)
        if self.alarm is None and statistic > self.threshold:
            self.alarm = Alarm(block.end_s, statistic, 1 if z > 0 else -1)
            return self.alarm
        return None


class RawThresholdDetector:
    """The naive monitor: alarm when a single residual leaves a fixed band around its baseline.

    It ignores the reference temperature, as a plain alarm band on a plot would.
    """

    def __init__(self, threshold_k: float, train_s: float = BlockConfig().train_s) -> None:
        self.threshold = threshold_k
        self.train_s = train_s
        self.max_statistic = 0.0
        self.alarm: Alarm | None = None
        self._start_s: float | None = None
        self._training: list[float] = []
        self._center: float | None = None

    def update(
        self, t_s: float, residual_k: float, reference_temperature_k: float
    ) -> Alarm | None:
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
