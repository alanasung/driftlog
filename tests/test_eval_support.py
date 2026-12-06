from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from drift_study import longest_excursion_hours
from link_study import predicted_recovery
from render_tables import BEGIN_MARKER, END_MARKER, render
from stats import quantile, quantile_exceedance_tail, wilson_interval

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_wilson_interval_matches_a_worked_value() -> None:
    low, high = wilson_interval(5, 100)
    assert low == pytest.approx(0.0215, abs=1e-3)
    assert high == pytest.approx(0.1118, abs=1e-3)


def test_wilson_interval_is_not_degenerate_at_zero_successes() -> None:
    low, high = wilson_interval(0, 100)
    assert low == 0.0
    assert high > 0.03


def test_exceedance_tail_matches_simulated_calibration() -> None:
    # Draw calibration and test peaks from one distribution and count exceedances directly.
    rng = np.random.default_rng(0)
    counts = []
    for _ in range(4000):
        threshold = np.quantile(rng.random(300), 0.95, method="higher")
        counts.append(int((rng.random(400) > threshold).sum()))
    simulated = float(np.mean(np.asarray(counts) >= 32))
    assert quantile_exceedance_tail(300, 0.05, 400, 32) == pytest.approx(simulated, abs=0.01)
    assert quantile_exceedance_tail(300, 0.05, 400, 0) == pytest.approx(1.0)


def test_quantile_interpolates() -> None:
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5


def test_predicted_recovery_limits() -> None:
    assert predicted_recovery(0.0, 34.0) == 1.0
    assert predicted_recovery(1e-3, 34.0) == pytest.approx((1 - 1e-3) ** 280)


def test_excursion_requires_the_same_side() -> None:
    assert longest_excursion_hours([1.0, 1.0, -1.0, -1.0, 0.0], 0.5) == pytest.approx(0.2)
    assert longest_excursion_hours([1.0, 1.0, 1.0, 0.0, 1.0], 0.5) == pytest.approx(0.3)


def test_readme_tables_match_results_json() -> None:
    results = json.loads((REPO_ROOT / "results" / "results.json").read_text())
    readme = (REPO_ROOT / "README.md").read_text()
    block = readme[readme.index(BEGIN_MARKER) + len(BEGIN_MARKER) : readme.index(END_MARKER)]
    assert block.strip() == render(results, REPO_ROOT / "results").strip()
