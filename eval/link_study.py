"""Frame recovery of the real firmware output under injected line faults."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from driftlog.decoder import StreamDecoder
from driftlog.sim.harness import run_firmware
from driftlog.sim.line import LineConfig, impair
from driftlog.sim.physics import Scenario, simulate

FRAMES_PER_RUN = 20_000
RUNS_PER_CONDITION = 10
_ROOT_SEED = 0x11AC


@dataclass(frozen=True, slots=True)
class LinkCondition:
    name: str
    line: LineConfig


CONDITIONS = (
    LinkCondition("clean", LineConfig()),
    LinkCondition("ber_1e-6", LineConfig(bit_error_rate=1e-6)),
    LinkCondition("ber_1e-5", LineConfig(bit_error_rate=1e-5)),
    LinkCondition("ber_1e-4", LineConfig(bit_error_rate=1e-4)),
    LinkCondition("ber_1e-3", LineConfig(bit_error_rate=1e-3)),
    LinkCondition("ber_1e-2", LineConfig(bit_error_rate=1e-2)),
    LinkCondition("bursts", LineConfig(burst_rate_per_byte=1e-3, burst_mean_bytes=16.0)),
    LinkCondition("dropouts", LineConfig(dropout_rate_per_byte=1e-4, dropout_mean_bytes=256.0)),
    LinkCondition("byte_slips", LineConfig(slip_rate_per_byte=1e-3)),
    LinkCondition(
        "combined",
        LineConfig(
            bit_error_rate=1e-4,
            burst_rate_per_byte=1e-4,
            dropout_rate_per_byte=1e-5,
            slip_rate_per_byte=1e-4,
        ),
    ),
)


def run_link_trial(job: tuple[int, int]) -> dict[str, Any]:
    condition_index, trial = job
    condition = CONDITIONS[condition_index]
    sequence = np.random.SeedSequence([_ROOT_SEED, condition_index, trial])
    physics_seed, line_seed = sequence.spawn(2)

    scenario = Scenario(hours=FRAMES_PER_RUN * 10.0 / 3600.0)
    clean = run_firmware(simulate(scenario, physics_seed).stimulus)
    originals = {frame.seq: frame for frame in StreamDecoder().feed(clean)}
    wire_bytes_per_frame = len(clean) / len(originals)

    received = impair(clean, condition.line, np.random.default_rng(line_seed))
    decoder = StreamDecoder()
    frames = decoder.feed(received)
    recovered = sum(1 for frame in frames if originals.get(frame.seq) == frame)
    stats = decoder.stats

    return {
        "condition": condition.name,
        "sent": len(originals),
        "recovered": recovered,
        "silent_corruptions": len(frames) - recovered,
        "corrupt_segments": stats.corrupt_segments,
        "missing_reported": stats.frames_missing,
        "lost": len(originals) - recovered,
        "wire_bytes_per_frame": wire_bytes_per_frame,
    }


def predicted_recovery(bit_error_rate: float, wire_bytes: float) -> float:
    """A frame survives if its own bytes and the delimiter before it are all intact."""
    return float((1.0 - bit_error_rate) ** (8.0 * (wire_bytes + 1.0)))


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for condition in CONDITIONS:
        rows = [t for t in trials if t["condition"] == condition.name]
        sent = sum(r["sent"] for r in rows)
        recovered = sum(r["recovered"] for r in rows)
        rates = [r["recovered"] / r["sent"] for r in rows]
        lost = sum(r["lost"] for r in rows)
        reported = sum(r["missing_reported"] for r in rows)
        entry: dict[str, Any] = {
            "line": asdict(condition.line),
            "runs": len(rows),
            "frames_sent": sent,
            "frames_recovered": recovered,
            "recovery_rate": recovered / sent,
            "recovery_rate_min": min(rates),
            "recovery_rate_max": max(rates),
            "silent_corruptions": sum(r["silent_corruptions"] for r in rows),
            "corrupt_segments": sum(r["corrupt_segments"] for r in rows),
            "frames_lost": lost,
            "frames_reported_missing": reported,
            "loss_accounted_fraction": reported / lost if lost else None,
        }
        is_pure_ber = condition.line == LineConfig(bit_error_rate=condition.line.bit_error_rate)
        if is_pure_ber and condition.line.bit_error_rate > 0.0:
            entry["predicted_recovery_rate"] = predicted_recovery(
                condition.line.bit_error_rate, rows[0]["wire_bytes_per_frame"]
            )
        summary[condition.name] = entry
    return summary


def run_link_study(parallel_map: Callable[..., list[Any]]) -> dict[str, Any]:
    jobs = [(c, t) for c in range(len(CONDITIONS)) for t in range(RUNS_PER_CONDITION)]
    return {
        "frames_per_run": FRAMES_PER_RUN,
        "runs_per_condition": RUNS_PER_CONDITION,
        "conditions": summarize(parallel_map(run_link_trial, jobs)),
    }
