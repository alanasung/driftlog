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
