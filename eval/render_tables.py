"""Renders results.json into the README so that reported numbers are never typed by hand."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BEGIN_MARKER = "<!-- results:begin -->"
END_MARKER = "<!-- results:end -->"


def _percent(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value * 100.0:.{digits}f} %"


def _hours(value: float | None) -> str:
    return "not reached" if value is None else f"{value:.1f} h"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def link_table(link: dict[str, Any]) -> str:
    rows = []
    for name, entry in link["conditions"].items():
        rows.append(
            [
                name,
                f"{entry['frames_sent']:,}",
                _percent(entry["recovery_rate"]),
                _percent(entry.get("predicted_recovery_rate")),
                f"{entry['corrupt_segments']:,}",
                str(entry["silent_corruptions"]),
                _percent(entry["loss_accounted_fraction"], 2),
            ]
        )
    return _table(
        [
            "Line condition",
            "Frames sent",
            "Recovered",
            "Predicted",
            "Corrupt segments rejected",
            "Corrupt frames accepted",
            "Losses reported by gap accounting",
        ],
        rows,
    )


def false_alarm_table(drift: dict[str, Any]) -> str:
    labels = {
        "cusum": "CUSUM on block means",
        "block_threshold": "Fixed threshold on block means",
        "raw_threshold": "Fixed threshold on raw samples (naive)",
    }
    rows = []
    for alpha_key, by_detector in drift["null_test"].items():
        target = alpha_key.removeprefix("alpha_")
        for name, entry in by_detector.items():
            low, high = entry["false_alarm_rate_ci95"]
            rows.append(
                [
                    target,
                    labels[name],
                    f"{drift['thresholds'][alpha_key][name]:.4g}",
                    f"{entry['false_alarm_runs']} / {entry['runs']}",
                    f"{_percent(entry['false_alarm_rate'], 1)} "
                    f"({_percent(low, 1)} to {_percent(high, 1)})",
                ]
            )
    return _table(
        ["Target per run", "Detector", "Calibrated threshold", "False alarms", "Rate (95 % CI)"],
        rows,
    )


def detection_table(drift: dict[str, Any], alpha_key: str) -> str:
    rows = []
    for name, by_alpha in drift["cases"].items():
        entry = by_alpha[alpha_key]
        row = [name]
        for detector in ("cusum", "block_threshold", "raw_threshold"):
            result = entry[detector]
            row.append(
                f"{_percent(result['detection_rate'], 1)}, "
                f"{_hours(result['median_delay_h_counting_misses'])}"
            )
        rows.append(row)
    return _table(
        [
            "Injected fault",
            "CUSUM: detected, median delay",
            "Block threshold: detected, median delay",
            "Raw threshold: detected, median delay",
        ],
        rows,
    )


def throughput_table(throughput: dict[str, Any]) -> str:
    labels = {
        "decode_only_pipe": "Firmware to decoder, pipe",
        "decode_only_pty": "Firmware to decoder, pty",
        "full_pipeline_pipe": "Full pipeline with SQLite, pipe",
    }
    rows = [
        [
            label,
            f"{throughput[key]['median_frames_per_s']:,.0f}",
            f"{throughput[key]['min_frames_per_s']:,.0f}",
            f"{throughput[key]['median_mbytes_per_s']:.2f}",
        ]
        for key, label in labels.items()
    ]
    return _table(["Path", "Median frames/s", "Slowest run frames/s", "Median MB/s"], rows)


def first_design_section(path: Path) -> str:
    """Keeps the superseded detector's results visible next to the revised ones."""
    drift = json.loads(path.read_text())["drift"]
    return (
        "### Superseded first design\n\n"
        "The first detector estimated its noise scale separately in each run's 12 h training "
        f"window and calibrated to h = {drift['thresholds']['alpha_0.05']['cusum']:.1f}. "
        "Suspecting an underestimated scale, I replaced it with the pooled scale above "
        "and replaced all test seeds. That did not bring h down, so the suspicion was "
        "wrong or incomplete. "
        "The first design's results, from "
        f"{next(iter(drift['cases'].values()))['alpha_0.05']['cusum']['runs']} runs per fault:"
        "\n\n" + detection_table(drift, "alpha_0.05")
    )


def render(results: dict[str, Any], first_design: Path | None = None) -> str:
    drift = results["drift"]
    throughput = results["throughput"]
    computed = throughput["computed_not_measured"]
    environment = results["environment"]
    sections = [
        f"Generated by `make eval` on {environment['platform']} ({environment['cpu_count']} "
        f"CPUs) in {results['timings']['total_s']:.0f} s.",
        "### Frame recovery under line faults\n\n"
        f"{results['link']['runs_per_condition']} runs of "
        f"{results['link']['frames_per_run']:,} frames per condition. \"Predicted\" is "
        "(1 - BER)^(8 (L + 1)) for a frame of L wire bytes, an independent check on the "
        "decoder.\n\n"
        + link_table(results["link"]),
        "### Drift detector false alarms\n\n"
        f"The noise scale ({drift['pooled_scale_k'] * 1e3:.2f} mK) came from "
        f"{drift['scale_runs']} drift-free {drift['run_hours']:.0f} h runs and thresholds from "
        f"{drift['calibration_runs']} more. Rates below are from separate test seeds. In a "
        "drift-free run the residual's longest same-sided excursion beyond the CUSUM reference "
        f"value has a median length of {drift['median_longest_null_excursion_h']:.1f} h.\n\n"
        + false_alarm_table(drift),
        "### Drift detection\n\n"
        f"Each cell covers {next(iter(drift['cases'].values()))['alpha_0.05']['cusum']['runs']} "
        "runs at the 5 % per-run false-alarm calibration. Delay is measured from the true onset. "
        "A miss counts as infinite delay, so \"not reached\" means at most half of the runs "
        "alarmed after onset.\n\n" + detection_table(drift, "alpha_0.05"),
        "### Throughput\n\n"
        + throughput_table(throughput)
        + f"\n\nEach frame is {throughput['wire_bytes_per_frame']:.0f} bytes on the wire. "
        "Computed, not measured: a 115200 baud UART carries at most "
        f"{computed['uart_115200_max_frames_per_s']:.0f} frames/s, and a scan of "
        f"{computed['conversions_per_scan']} conversions takes "
        f"{computed['scan_time_s_at_20_sps_adc']:.1f} s on a 20 samples/s ADC.",
    ]
    if first_design is not None and first_design.exists():
        sections.append(first_design_section(first_design))
    return "\n\n".join(sections)


def update_readme(results: dict[str, Any], readme: Path) -> None:
    text = readme.read_text()
    start = text.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = text.index(END_MARKER)
    first_design = readme.parent / "results" / "results_v1_per_run_scale.json"
    readme.write_text(text[:start] + "\n" + render(results, first_design) + "\n" + text[end:])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    update_readme(json.loads((root / "results" / "results.json").read_text()), root / "README.md")
    sys.exit(0)
