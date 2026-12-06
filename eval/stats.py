"""Small statistics helpers shared by the evaluation studies."""

from __future__ import annotations

import math


def wilson_interval(successes: int, trials: int, z: float = 1.959963985) -> tuple[float, float]:
    """95 % Wilson score interval for a binomial proportion."""
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def quantile(values: list[float], fraction: float) -> float:
    """Linear-interpolation quantile of a non-empty list."""
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def quantile_exceedance_tail(
    calibration_runs: int, alpha: float, test_runs: int, observed: int
) -> float:
    """P(at least `observed` of `test_runs` exceed a threshold set from calibration runs).

    The threshold is the order statistic numpy's quantile(1 - alpha, method="higher") picks.
    Whatever the statistic's distribution, the probability that a fresh run exceeds the r-th
    smallest of n calibration values is Beta(n - r + 1, r), so the count of test exceedances is
    beta-binomial. This is the spread a correctly calibrated detector shows on finite runs.
    """
    rank = math.ceil((1.0 - alpha) * (calibration_runs - 1)) + 1
    a, b = calibration_runs - rank + 1, rank

    def log_beta(x: float, y: float) -> float:
        return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)

    total = 0.0
    for k in range(observed, test_runs + 1):
        log_choose = (
            math.lgamma(test_runs + 1) - math.lgamma(k + 1) - math.lgamma(test_runs - k + 1)
        )
        total += math.exp(log_choose + log_beta(k + a, test_runs - k + b) - log_beta(a, b))
    return total
