from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from driftlog.calibration import CallendarVanDusen
from driftlog.cli import open_serial
from driftlog.decoder import StreamDecoder
from driftlog.drift import CusumDetector
from driftlog.framing import STATUS_OK
from driftlog.pipeline import Monitor
from driftlog.sim.harness import describe_firmware, run_firmware, stream_firmware
from driftlog.sim.line import LineConfig, impair
from driftlog.sim.physics import ScanLayout, Scenario, simulate
from driftlog.store import SampleStore


def pt100_monitor(**kwargs: object) -> Monitor:
    return Monitor([CallendarVanDusen(), CallendarVanDusen()], **kwargs)  # type: ignore[arg-type]


def test_simulator_layout_matches_the_compiled_firmware() -> None:
    assert describe_firmware().layout() == ScanLayout()


def test_firmware_recovers_true_temperature_through_the_full_chain() -> None:
    run = simulate(Scenario(hours=2.0), 21)
    monitor = pt100_monitor()
    samples = monitor.feed(run_firmware(run.stimulus))
    assert len(samples) == Scenario(hours=2.0).scans
    assert all(c.status == STATUS_OK for s in samples for c in s.frame.channels)

    measured = np.array([s.temperatures_k[1] - 273.15 for s in samples])
    error = measured - run.true_temperature_c[1]
    # R0 tolerance of +/-0.06 ohm is about 0.16 K; self-heating adds roughly 40 mK.
    assert abs(float(error.mean())) < 0.25
    assert float(error.std()) < 0.005


def test_excitation_scale_error_is_cancelled_by_the_ratio() -> None:
    run = simulate(Scenario(hours=0.5), 22)
    baseline = pt100_monitor().feed(run_firmware(run.stimulus))

    layout = ScanLayout()
    record = np.dtype([("t_us", "<u8"), ("codes", "<i4", (layout.conversions_per_scan,))])
    scaled = np.frombuffer(run.stimulus, dtype=record).copy()
    scaled["codes"] = np.rint(scaled["codes"] * 0.9).astype(np.int32)
    perturbed = pt100_monitor().feed(run_firmware(scaled.tobytes()))

    difference = [
        a.temperatures_k[0] - b.temperatures_k[0]
        for a, b in zip(baseline, perturbed, strict=True)
    ]
    assert max(abs(d) for d in difference) < 1e-3


def test_pipe_and_pty_transports_deliver_identical_bytes() -> None:
    run = simulate(Scenario(hours=1.0), 23)
    assert run_firmware(run.stimulus, "pipe") == run_firmware(run.stimulus, "pty")


def test_abandoning_the_stream_does_not_hang() -> None:
    run = simulate(Scenario(hours=24.0), 24)
    stream = stream_firmware(run.stimulus)
    next(stream)
    stream.close()


def test_simulation_is_reproducible_per_seed() -> None:
    scenario = Scenario(hours=0.5)
    assert simulate(scenario, 5).stimulus == simulate(scenario, 5).stimulus
    assert simulate(scenario, 5).stimulus != simulate(scenario, 6).stimulus


def test_injected_ramp_appears_in_the_residual() -> None:
    onset_s = 2.0 * 3600.0
    rate = 0.1
    scenario = Scenario(hours=6.0, drift_rate_k_per_h=rate, onset_s=onset_s)
    drifted = pt100_monitor().feed(run_firmware(simulate(scenario, 25).stimulus))
    clean = pt100_monitor().feed(run_firmware(simulate(Scenario(hours=6.0), 25).stimulus))
    # Same seed, same nuisance processes: the difference isolates the injected drift.
    change = drifted[-1].residual_k - clean[-1].residual_k
    assert change == pytest.approx(rate * 4.0, rel=0.05)


def test_common_mode_drift_cancels_in_the_residual() -> None:
    scenario = Scenario(hours=6.0, common_mode_rate_k_per_h=0.1, onset_s=2.0 * 3600.0)
    drifted = pt100_monitor().feed(run_firmware(simulate(scenario, 26).stimulus))
    clean = pt100_monitor().feed(run_firmware(simulate(Scenario(hours=6.0), 26).stimulus))
    assert abs(drifted[-1].residual_k - clean[-1].residual_k) < 0.002


def test_impaired_stream_loses_frames_without_breaking_accounting() -> None:
    run = simulate(Scenario(hours=8.0), 27)
    clean = run_firmware(run.stimulus)
    config = LineConfig(
        bit_error_rate=1e-4,
        burst_rate_per_byte=1e-4,
        dropout_rate_per_byte=1e-4,
        slip_rate_per_byte=1e-4,
    )
    received = impair(clean, config, np.random.default_rng(1))

    originals = {f.seq: f for f in StreamDecoder().feed(clean)}
    decoder = StreamDecoder()
    frames = decoder.feed(received)
    assert 0 < len(frames) < len(originals)
    assert all(frame == originals[frame.seq] for frame in frames)

    stats = decoder.stats
    assert stats.bytes_in == stats.bytes_accepted + stats.bytes_discarded + decoder.pending_bytes
    span = frames[-1].seq - frames[0].seq + 1
    assert stats.frames_accepted + stats.frames_missing == span


def test_clean_line_is_returned_unchanged() -> None:
    data = bytes(range(256)) * 10
    assert impair(data, LineConfig(), np.random.default_rng(0)) == data


def test_store_keeps_every_sample_and_ignores_replays(tmp_path: Path) -> None:
    path = tmp_path / "run.sqlite"
    stimulus = simulate(Scenario(hours=1.0), 28).stimulus
    wire = run_firmware(stimulus)

    store = SampleStore(path, batch_size=7)
    monitor = pt100_monitor(store=store)
    monitor.feed(wire)
    pt100_monitor(store=store).feed(wire)
    store.close()

    with sqlite3.connect(path) as connection:
        count, low, high = connection.execute(
            "SELECT COUNT(*), MIN(temperature_0_k), MAX(temperature_0_k) FROM samples"
        ).fetchone()
    assert count == Scenario(hours=1.0).scans
    assert 280.0 < low <= high < 310.0


def test_online_monitor_alarm_matches_offline_replay() -> None:
    scenario = Scenario(hours=48.0, drift_rate_k_per_h=0.02, onset_s=24.0 * 3600.0)
    wire = run_firmware(simulate(scenario, 29).stimulus)

    online = CusumDetector(threshold=8.0)
    samples = pt100_monitor(detector=online).feed(wire)
    offline = CusumDetector(threshold=8.0)
    for sample in samples:
        offline.update(sample.frame.t_us / 1e6, sample.residual_k, sample.temperatures_k[1])

    assert online.alarm is not None
    assert online.alarm == offline.alarm


def test_monitor_reads_a_serial_device_node() -> None:
    wire = run_firmware(simulate(Scenario(hours=0.5), 30).stimulus)
    master, slave = os.openpty()
    fd = open_serial(os.ttyname(slave), 115200)
    writer = threading.Thread(target=os.write, args=(master, wire[:1024]), daemon=True)
    writer.start()

    monitor = pt100_monitor()
    received = 0
    while received < 1024:
        chunk = os.read(fd, 4096)
        received += len(chunk)
        monitor.feed(chunk)
    writer.join()
    os.close(fd)
    os.close(slave)
    os.close(master)
    assert monitor.decoder.stats.frames_accepted == 1024 // 34
