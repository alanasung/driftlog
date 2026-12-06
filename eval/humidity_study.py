"""Humidity channel: damaged replies must be flagged and good readings must match the air."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from driftlog.calibration import KELVIN_OFFSET, CallendarVanDusen
from driftlog.humidity import HUMIDITY_CRC_ERROR, HUMIDITY_NO_RESPONSE, HUMIDITY_OK
from driftlog.pipeline import Monitor
from driftlog.sim.harness import run_firmware
from driftlog.sim.physics import Scenario, simulate

RUNS = 20
RUN_HOURS = 24.0
_ROOT_SEED = 0x41E


def humidity_run(seed: int) -> dict[str, Any]:
    scenario = Scenario(hours=RUN_HOURS)
    run = simulate(scenario, np.random.SeedSequence([_ROOT_SEED, seed]))
    assert run.air is not None
    samples = Monitor([CallendarVanDusen(), CallendarVanDusen()]).feed(run_firmware(run.stimulus))
    statuses = np.array([s.frame.humidity.status for s in samples])
    good = statuses == HUMIDITY_OK
    damaged = run.air.no_response | run.air.bit_flipped
    rh = np.array([s.relative_humidity_percent for s in samples])
    air_c = np.array([s.air_temperature_k for s in samples]) - KELVIN_OFFSET
    rh_error = rh[good] - run.air.relative_humidity_percent[good]
    air_error = air_c[good] - run.air.temperature_c[good]
    return {
        "reads": len(samples),
        "injected_no_response": int(run.air.no_response.sum()),
        "injected_bit_flips": int(run.air.bit_flipped.sum()),
        "flagged_no_response": int((statuses == HUMIDITY_NO_RESPONSE).sum()),
        "flagged_crc_error": int((statuses == HUMIDITY_CRC_ERROR).sum()),
        "damaged_reads_passed_as_good": int((damaged & good).sum()),
        "good_reads_flagged": int((~damaged & ~good).sum()),
        "rh_offset_percent": float(rh_error.mean()),
        "rh_noise_percent": float(rh_error.std()),
        "air_noise_k": float(air_error.std()),
        "rh_range_percent": [float(np.nanmin(rh)), float(np.nanmax(rh))],
    }


def run_humidity_study(parallel_map: Callable[..., list[Any]]) -> dict[str, Any]:
    runs = parallel_map(humidity_run, list(range(RUNS)))
    totals = {
        key: sum(run[key] for run in runs)
        for key in (
            "reads",
            "injected_no_response",
            "injected_bit_flips",
            "flagged_no_response",
            "flagged_crc_error",
            "damaged_reads_passed_as_good",
            "good_reads_flagged",
        )
    }
    scenario = Scenario()
    return {
        "runs": RUNS,
        "run_hours": RUN_HOURS,
        "no_response_rate": scenario.humidity_no_response_rate,
        "bit_flip_rate": scenario.humidity_bit_flip_rate,
        **totals,
        "max_abs_rh_offset_percent": max(abs(run["rh_offset_percent"]) for run in runs),
        "median_rh_noise_percent": float(np.median([run["rh_noise_percent"] for run in runs])),
        "median_air_noise_k": float(np.median([run["air_noise_k"] for run in runs])),
        "rh_range_percent": [
            min(run["rh_range_percent"][0] for run in runs),
            max(run["rh_range_percent"][1] for run in runs),
        ],
    }
