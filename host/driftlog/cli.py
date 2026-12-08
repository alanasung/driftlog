"""Command line entry points: a simulated demo and a monitor for a real serial device."""

from __future__ import annotations

import argparse
import json
import os
import sys
import termios
import time
import tty
from collections import deque
from collections.abc import Generator, Iterable
from pathlib import Path

import numpy as np

from driftlog.calibration import CallendarVanDusen
from driftlog.drift import BlockThresholdDetector, CusumDetector
from driftlog.panel import Acquisition, PanelDetector, PanelServer, PanelSource, serve
from driftlog.pipeline import Monitor, ProcessedSample
from driftlog.readout import TREND_POINTS, render_panel
from driftlog.sim.harness import REPO_ROOT, describe_firmware, stream_firmware
from driftlog.sim.line import LineConfig, impair
from driftlog.sim.physics import Scenario, simulate
from driftlog.store import SampleStore

RESULTS_PATH = REPO_ROOT / "results" / "results.json"
FALLBACK_CUSUM = (8.0, 2.5e-3, 0.0)
FALLBACK_BLOCK = (4.0, 3.7e-3)
_TREND_DECIMATION = 36
_BAUD_CONSTANTS = {
    9600: termios.B9600,
    57600: termios.B57600,
    115200: termios.B115200,
    230400: termios.B230400,
}


def calibrated_cusum() -> tuple[float, float, float]:
    """Returns (h, innovation scale in kelvin, AR coefficient) from `make eval`, or fallbacks
    if it has not been run."""
    try:
        drift = json.loads(RESULTS_PATH.read_text())["drift"]
        return (
            float(drift["thresholds"]["alpha_0.05"]["cusum"]),
            float(drift["innovation_scale_k"]),
            float(drift["ar_coefficient"]),
        )
    except (OSError, KeyError, ValueError):
        return FALLBACK_CUSUM


def calibrated_block_threshold() -> tuple[float, float]:
    """Returns (threshold in scale units, scale in kelvin) from `make eval`, or fallbacks."""
    try:
        drift = json.loads(RESULTS_PATH.read_text())["drift"]
        return (
            float(drift["thresholds"]["alpha_0.05"]["block_threshold"]),
            float(drift["pooled_scale_k"]),
        )
    except (OSError, KeyError, ValueError):
        return FALLBACK_BLOCK


def build_cusum(threshold: float) -> CusumDetector:
    _, scale_k, phi = calibrated_cusum()
    return CusumDetector(threshold, fixed_scale_k=scale_k, ar_coefficient=phi)


class PanelWriter:
    """Redraws in place on a terminal and prints occasional snapshots otherwise."""

    def __init__(self, detector: CusumDetector, monitor: Monitor, snapshot_scans: int) -> None:
        self._detector = detector
        self._monitor = monitor
        self._interactive = sys.stdout.isatty()
        self._every = 30 if self._interactive else snapshot_scans
        self._trend: deque[float] = deque(maxlen=TREND_POINTS)
        self._count = 0

    def show(self, samples: Iterable[ProcessedSample]) -> None:
        for sample in samples:
            self._count += 1
            if self._count % _TREND_DECIMATION == 0:
                self._trend.append(sample.residual_k * 1e3)
            if self._count % self._every == 0 or sample.alarm is not None:
                self._draw(sample)

    def _draw(self, sample: ProcessedSample) -> None:
        panel = render_panel(sample, self._monitor.decoder.stats, self._detector, self._trend)
        prefix = "\x1b[H\x1b[J" if self._interactive else ""
        print(f"{prefix}{panel}\n", flush=True)


def run_demo(args: argparse.Namespace) -> int:
    onset_s = args.onset_hours * 3600.0
    scenario = Scenario(
        hours=args.hours, drift_rate_k_per_h=args.drift_mk_per_h * 1e-3, onset_s=onset_s
    )
    run = simulate(scenario, args.seed, describe_firmware().layout())
    line = LineConfig(
        bit_error_rate=args.ber, dropout_rate_per_byte=2e-5, dropout_mean_bytes=1200.0
    )
    rng = np.random.default_rng(args.seed + 1)

    args.db.parent.mkdir(parents=True, exist_ok=True)
    args.db.unlink(missing_ok=True)
    store = SampleStore(args.db)
    detector = build_cusum(args.cusum_h)
    monitor = Monitor([CallendarVanDusen(), CallendarVanDusen()], detector, store)
    panel = PanelWriter(detector, monitor, snapshot_scans=max(1, scenario.scans // 6))

    pause_s = 256 / args.scans_per_second
    pending = bytearray()
    for chunk in stream_firmware(run.stimulus, transport="pty"):
        pending += chunk
        while len(pending) >= 8192:
            received = impair(bytes(pending[:8192]), line, rng)
            del pending[:8192]
            panel.show(monitor.feed(received))
            time.sleep(pause_s)
    panel.show(monitor.feed(impair(bytes(pending), line, rng)))

    stats = monitor.decoder.stats
    store.add_link_stats(int(scenario.hours * 3.6e9), stats.as_dict())
    stored = store.count_samples()
    store.close()

    print(f"frames accepted: {stats.frames_accepted} of {scenario.scans} sent")
    print(f"corrupt segments: {stats.corrupt_segments}, frames missing: {stats.frames_missing}")
    if detector.alarm is None:
        print("no drift alarm raised")
    else:
        delay_h = (detector.alarm.t_s - onset_s) / 3600.0
        print(f"drift alarm {delay_h:.1f} h after the injected onset")
    print(f"{stored} samples stored in {args.db}")
    return 0


def open_serial(path: str, baud: int) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_NOCTTY)
    tty.setraw(fd)
    attributes = termios.tcgetattr(fd)
    attributes[4] = attributes[5] = _BAUD_CONSTANTS[baud]
    termios.tcsetattr(fd, termios.TCSANOW, attributes)
    return fd


def run_monitor(args: argparse.Namespace) -> int:
    store = SampleStore(args.db)
    detector = build_cusum(args.cusum_h)
    monitor = Monitor([CallendarVanDusen(), CallendarVanDusen()], detector, store)
    panel = PanelWriter(detector, monitor, snapshot_scans=360)
    fd = open_serial(args.device, args.baud)
    try:
        while chunk := os.read(fd, 4096):
            panel.show(monitor.feed(chunk))
    except KeyboardInterrupt:
        pass
    finally:
        os.close(fd)
        store.add_link_stats(int(time.time() * 1e6), monitor.decoder.stats.as_dict())
        store.close()
    return 0


def _serial_chunks(fd: int) -> Generator[bytes]:
    try:
        while chunk := os.read(fd, 4096):
            yield chunk
    finally:
        os.close(fd)


def run_panel(args: argparse.Namespace) -> int:
    if args.device is None:
        scenario = Scenario(
            hours=args.hours, drift_rate_k_per_h=args.drift_mk_per_h * 1e-3,
            onset_s=args.onset_hours * 3600.0,
        )
        run = simulate(scenario, args.seed, describe_firmware().layout())
        source = PanelSource(
            chunks=stream_firmware(run.stimulus, transport="pty"),
            line=LineConfig(
                bit_error_rate=args.ber, dropout_rate_per_byte=2e-5, dropout_mean_bytes=1200.0
            ),
            seed=args.seed + 1,
            scans_per_second=args.scans_per_second,
            simulated=True,
        )
        description = (
            f"simulated {args.hours:g} h run, {args.drift_mk_per_h:g} mK/h drift injected at "
            f"{args.onset_hours:g} h, replayed at {args.scans_per_second:g} scans/s"
        )
    else:
        fd = open_serial(args.device, args.baud)
        source = PanelSource(_serial_chunks(fd), LineConfig(), 0, None, simulated=False)
        description = f"reading {args.device} at {args.baud} baud"

    block_threshold, block_scale_k = calibrated_block_threshold()
    detectors: dict[str, PanelDetector] = {
        "CUSUM": build_cusum(args.cusum_h),
        "Block threshold": BlockThresholdDetector(block_threshold, fixed_scale_k=block_scale_k),
    }
    monitor = Monitor([CallendarVanDusen(), CallendarVanDusen()])
    acquisition = Acquisition(monitor, detectors, source, args.log_dir)
    server = PanelServer(acquisition, args.host, args.port)
    print(f"driftlog panel: {description}", flush=True)
    print(f"open {server.url} (Ctrl-C to stop)", flush=True)
    serve(server, acquisition)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="driftlog")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run the simulated instrument with injected drift")
    demo.add_argument("--hours", type=float, default=48.0)
    demo.add_argument("--onset-hours", type=float, default=24.0)
    demo.add_argument("--drift-mk-per-h", type=float, default=5.0)
    demo.add_argument("--ber", type=float, default=1e-5)
    demo.add_argument("--seed", type=int, default=1)
    demo.add_argument("--scans-per-second", type=float, default=1500.0)
    demo.add_argument("--cusum-h", type=float, default=calibrated_cusum()[0])
    demo.add_argument("--db", type=Path, default=REPO_ROOT / "build" / "demo.sqlite")
    demo.set_defaults(handler=run_demo)

    monitor = commands.add_parser("monitor", help="read telemetry from a serial device")
    monitor.add_argument("--device", required=True)
    monitor.add_argument("--baud", type=int, choices=sorted(_BAUD_CONSTANTS), default=115200)
    monitor.add_argument("--cusum-h", type=float, default=calibrated_cusum()[0])
    monitor.add_argument("--db", type=Path, default=Path("driftlog.sqlite"))
    monitor.set_defaults(handler=run_monitor)

    panel = commands.add_parser("panel", help="live front panel in a local web browser")
    panel.add_argument("--device", help="read a serial device instead of the simulator")
    panel.add_argument("--baud", type=int, choices=sorted(_BAUD_CONSTANTS), default=115200)
    panel.add_argument("--hours", type=float, default=48.0)
    panel.add_argument("--onset-hours", type=float, default=24.0)
    panel.add_argument("--drift-mk-per-h", type=float, default=5.0)
    panel.add_argument("--ber", type=float, default=1e-5)
    panel.add_argument("--seed", type=int, default=1)
    panel.add_argument("--scans-per-second", type=float, default=60.0)
    panel.add_argument("--cusum-h", type=float, default=calibrated_cusum()[0])
    panel.add_argument("--host", default="127.0.0.1")
    panel.add_argument("--port", type=int, default=8765)
    panel.add_argument("--log-dir", type=Path, default=REPO_ROOT / "build" / "panel")
    panel.set_defaults(handler=run_panel)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
