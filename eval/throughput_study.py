"""Sustained throughput of the firmware-to-host path on this machine."""

from __future__ import annotations

import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from driftlog.calibration import CallendarVanDusen
from driftlog.decoder import StreamDecoder
from driftlog.drift import CusumDetector
from driftlog.pipeline import Monitor
from driftlog.sim.harness import Transport, describe_firmware, stream_firmware
from driftlog.sim.physics import Scenario, simulate
from driftlog.store import SampleStore

SCANS = 50_000
REPEATS = 3
UART_BAUD = 115200
UART_BITS_PER_BYTE = 10
EXAMPLE_ADC_SAMPLES_PER_S = 20.0


def _timed_decode(stimulus: bytes, transport: Transport) -> tuple[float, int, int]:
    decoder = StreamDecoder()
    start = time.perf_counter()
    frames = sum(len(decoder.feed(chunk)) for chunk in stream_firmware(stimulus, transport))
    return time.perf_counter() - start, frames, decoder.stats.bytes_in


def _timed_full_pipeline(stimulus: bytes) -> tuple[float, int, int]:
    with tempfile.TemporaryDirectory() as directory:
        store = SampleStore(Path(directory) / "throughput.sqlite")
        monitor = Monitor(
            [CallendarVanDusen(), CallendarVanDusen()], CusumDetector(math.inf), store
        )
        start = time.perf_counter()
        frames = sum(len(monitor.feed(chunk)) for chunk in stream_firmware(stimulus))
        store.close()
        elapsed = time.perf_counter() - start
    return elapsed, frames, monitor.decoder.stats.bytes_in



def _summarize(measurements: list[tuple[float, int, int]]) -> dict[str, Any]:
    frame_rates = [frames / elapsed for elapsed, frames, _ in measurements]
    byte_rates = [size / elapsed for elapsed, _, size in measurements]
    return {
        "repeats": len(measurements),
        "frames_per_run": measurements[0][1],
        "median_frames_per_s": statistics.median(frame_rates),
        "min_frames_per_s": min(frame_rates),
        "median_mbytes_per_s": statistics.median(byte_rates) / 1e6,
    }


def run_throughput_study() -> dict[str, Any]:
    scenario = Scenario(hours=SCANS * 10.0 / 3600.0)
    stimulus = simulate(scenario, 7).stimulus
    # Measured serially so that the timings do not compete with other workers.
    pipe = [_timed_decode(stimulus, "pipe") for _ in range(REPEATS)]
    pty = [_timed_decode(stimulus, "pty") for _ in range(REPEATS)]
    full = [_timed_full_pipeline(stimulus) for _ in range(REPEATS)]

    wire_bytes = pipe[0][2] / pipe[0][1]
    conversions = describe_firmware().layout().conversions_per_scan
    uart_bytes_per_s = UART_BAUD / UART_BITS_PER_BYTE
    return {
        "decode_only_pipe": _summarize(pipe),
        "decode_only_pty": _summarize(pty),
        "full_pipeline_pipe": _summarize(full),
        "wire_bytes_per_frame": wire_bytes,
        "computed_not_measured": {
            "uart_115200_max_frames_per_s": uart_bytes_per_s / wire_bytes,
            "conversions_per_scan": conversions,
            "scan_time_s_at_20_sps_adc": conversions / EXAMPLE_ADC_SAMPLES_PER_S,
        },
    }
