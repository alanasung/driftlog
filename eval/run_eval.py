"""Runs every study and writes results/results.json."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from calibration_study import run_calibration_study
from drift_study import run_drift_study
from humidity_study import run_humidity_study
from link_study import run_link_study
from render_tables import update_readme
from throughput_study import run_throughput_study

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "results.json")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    started = time.perf_counter()
    timings: dict[str, float] = {}

    # Throughput runs first and alone, before the worker pool loads the machine.
    mark = time.perf_counter()
    throughput = run_throughput_study()
    timings["throughput_s"] = time.perf_counter() - mark

    mark = time.perf_counter()
    calibration = run_calibration_study()
    timings["calibration_s"] = time.perf_counter() - mark

    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers) as pool:

        def parallel_map(function: Callable[[Any], Any], jobs: Iterable[Any]) -> list[Any]:
            return pool.map(function, list(jobs), chunksize=4)

        mark = time.perf_counter()
        link = run_link_study(parallel_map)
        timings["link_s"] = time.perf_counter() - mark

        mark = time.perf_counter()
        humidity = run_humidity_study(parallel_map)
        timings["humidity_s"] = time.perf_counter() - mark

        mark = time.perf_counter()
        drift = run_drift_study(parallel_map)
        timings["drift_s"] = time.perf_counter() - mark

    timings["total_s"] = time.perf_counter() - started
    results = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "workers": args.workers,
            "python": platform.python_version(),
        },
        "timings": timings,
        "throughput": throughput,
        "link": link,
        "humidity": humidity,
        "calibration": calibration,
        "drift": drift,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    update_readme(results, REPO_ROOT / "README.md")
    print(f"wrote {args.out} in {timings['total_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
