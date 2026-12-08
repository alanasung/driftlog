"""Renders results.json into the README so that reported numbers are never typed by hand."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from stats import quantile_exceedance_tail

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
        "cusum": "CUSUM",
        "block_threshold": "Fixed threshold on block means",
        "raw_threshold": "Fixed threshold on raw samples (naive)",
    }
    rows = []
    for alpha_key, by_detector in drift["null_test"].items():
        target = alpha_key.removeprefix("alpha_")
        for name, entry in by_detector.items():
            low, high = entry["false_alarm_rate_ci95"]
            tail = quantile_exceedance_tail(
                drift["calibration_runs"], float(target), entry["runs"], entry["false_alarm_runs"]
            )
            rows.append(
                [
                    target,
                    labels[name],
                    f"{drift['thresholds'][alpha_key][name]:.4g}",
                    f"{entry['false_alarm_runs']} / {entry['runs']}",
                    f"{_percent(entry['false_alarm_rate'], 1)} "
                    f"({_percent(low, 1)} to {_percent(high, 1)})",
                    f"{tail:.2f}",
                ]
            )
    return _table(
        [
            "Target per run",
            "Detector",
            "Calibrated threshold",
            "False alarms",
            "Rate (95 % CI)",
            "P(at least this many if calibrated)",
        ],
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


def humidity_section(humidity: dict[str, Any]) -> str:
    low, high = humidity["rh_range_percent"]
    rows = [
        ["Reads", f"{humidity['reads']:,}"],
        [
            "No reply (injected / flagged)",
            f"{humidity['injected_no_response']} / {humidity['flagged_no_response']}",
        ],
        [
            "Single bit flipped (injected / flagged by CRC-8)",
            f"{humidity['injected_bit_flips']} / {humidity['flagged_crc_error']}",
        ],
        ["Damaged reads passed as good", str(humidity["damaged_reads_passed_as_good"])],
        ["Good reads flagged", str(humidity["good_reads_flagged"])],
        [
            "Largest per-run RH offset from truth",
            f"{humidity['max_abs_rh_offset_percent']:.2f} %RH",
        ],
        ["Median RH scatter about that offset", f"{humidity['median_rh_noise_percent']:.3f} %RH"],
        ["Median air temperature scatter", f"{humidity['median_air_noise_k'] * 1e3:.1f} mK"],
        ["Relative humidity seen", f"{low:.1f} to {high:.1f} %RH"],
    ]
    return (
        "### Humidity channel\n\n"
        f"{humidity['runs']} runs of {humidity['run_hours']:.0f} h through the firmware, with "
        f"replies lost at a rate of {humidity['no_response_rate']:g} and one bit flipped at "
        f"{humidity['bit_flip_rate']:g} per read. Offsets and scatter are against the "
        "simulated air, so they only confirm that the chain reproduces the assumed sensor "
        "model.\n\n" + _table(["Quantity", "Value"], rows)
    )


def _mk(kelvin: float) -> str:
    return f"{kelvin * 1e3:,.1f} mK"


def _table_label(row: dict[str, Any]) -> str:
    unit = "log10 ohm" if row["data_format"] == 4 else "ohm"
    resolution = "" if row["quantized"] else ", unrounded"
    return f"{row['breakpoints']} ({unit}{resolution})"


def calibration_section(calibration: dict[str, Any]) -> str:
    ntc = calibration["ntc"]
    band_names = [f"{low:g} to {high:g} K" for low, high in ntc["bands_k"]]
    ntc_rows = [
        [_table_label(row)]
        + [_mk(value) for value in row["max_abs_error_k_by_band"]]
        + [f"{row['max_relative_error'] * 100.0:.3f} %"]
        for row in ntc["rows"]
    ]
    platinum = calibration["platinum"]
    low, high = platinum["range_k"]
    pt_rows = [
        [_table_label(row), _mk(row["max_abs_error_k_by_band"][0])] for row in platinum["rows"]
    ]
    uncovered = max(row["uncovered_grid_points"] for row in ntc["rows"] + platinum["rows"])
    return (
        "### Calibration tables\n\n"
        "Synthetic sensors only, no genuine Lake Shore curve. Each table is interpolated "
        "linearly in its sensor units, as Lake Shore instruments do, and compared with the "
        f"closed-form curve it was sampled from at {calibration['grid_points']:,} temperatures. "
        "Tables are rounded to the instrument setting resolution (0.00001 log10 ohm, 0.001 ohm, "
        "six significant digits in kelvin) unless marked unrounded. Rounding narrows each table "
        f"slightly, so up to {uncovered} grid points at its ends read as out of range.\n\n"
        f"Synthetic NTC sensor, ln(R / {ntc['r_inf_ohm']:g} ohm) = "
        f"({ntc['t0_k']:g} K / T)^{ntc['exponent']:g}, breakpoints evenly spaced in log T. "
        "Largest error:\n\n"
        + _table(["Breakpoints (units)", *band_names, "Relative"], ntc_rows)
        + f"\n\nPt100 by Callendar-Van Dusen, {low:g} to {high:g} K, breakpoints evenly spaced "
        "in T:\n\n"
        + _table(["Breakpoints (units)", "Largest error"], pt_rows)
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


FIRST_DESIGN = "results_v1_per_run_scale.json"
SECOND_DESIGN = "results_v2_pooled_scale.json"


def _runs_per_fault(drift: dict[str, Any]) -> int:
    return int(next(iter(drift["cases"].values()))["alpha_0.05"]["cusum"]["runs"])


def earlier_designs_section(results_dir: Path) -> str:
    """Keeps the superseded detectors' results visible next to the current ones."""
    first = json.loads((results_dir / FIRST_DESIGN).read_text())["drift"]
    second = json.loads((results_dir / SECOND_DESIGN).read_text())["drift"]
    return (
        "### Superseded designs\n\n"
        "**Second design** (`results/" + SECOND_DESIGN + "`). The CUSUM ran directly on block "
        "means standardized by a scale pooled over "
        f"{second['scale_runs']} drift-free runs "
        f"({second['pooled_scale_k'] * 1e3:.2f} mK), with no lag compensation and no "
        f"prewhitening, and calibrated to h = {second['thresholds']['alpha_0.05']['cusum']:.1f}. "
        f"Thresholds came from {second['calibration_runs']} calibration runs.\n\n"
        + false_alarm_table(second)
        + "\n\nResults from "
        f"{_runs_per_fault(second)} runs per fault:\n\n"
        + detection_table(second, "alpha_0.05")
        + "\n\n**First design** (`results/" + FIRST_DESIGN + "`). The detector estimated its "
        "noise scale separately in each run's 12 h training window and calibrated to "
        f"h = {first['thresholds']['alpha_0.05']['cusum']:.1f}. Results from "
        f"{_runs_per_fault(first)} runs per fault:\n\n"
        + detection_table(first, "alpha_0.05")
    )


def noise_model_text(drift: dict[str, Any]) -> str:
    independent = drift["independent_input_thresholds"]
    return (
        f"All constants come from {drift['scale_runs']} drift-free {drift['run_hours']:.0f} h "
        "runs and thresholds from "
        f"{drift['calibration_runs']} more. Rates below are from separate test seeds.\n\n"
        "- Lag compensation reduced the RMS block-mean deviation from "
        f"{drift['uncompensated_scale_k'] * 1e3:.2f} mK to {drift['pooled_scale_k'] * 1e3:.2f} mK "
        "(median learned lag coefficient magnitude "
        f"{drift['median_abs_lag_coefficient_s']:.1f} s). The block threshold uses the "
        "compensated scale.\n"
        f"- The CUSUM's AR(1) coefficient is {drift['ar_coefficient']:.3f} and its innovation "
        f"scale {drift['innovation_scale_k'] * 1e3:.2f} mK. After prewhitening, its input has "
        f"autocorrelation {drift['cusum_input_lag1_autocorrelation']:.3f} at lag 1 and "
        f"{drift['cusum_input_lag10_autocorrelation']:.3f} at lag 10 (1 h).\n"
        "- The same CUSUM fed independent N(0, 1) input would need "
        f"h = {independent['alpha_0.05']:.1f} (5 %) and {independent['alpha_0.01']:.1f} (1 %). "
        "In a drift-free run, the longest same-sided excursion of the CUSUM input beyond k has "
        f"a median length of {drift['median_longest_null_excursion_h']:.1f} h.\n\n"
        "The last column is the chance of seeing at least the observed count of false alarms "
        "when the threshold is a correctly computed quantile of the calibration runs, which "
        "accounts for both the finite calibration set and the finite test set."
    )


def render(results: dict[str, Any], results_dir: Path | None = None) -> str:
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
        "### Drift detector false alarms\n\n" + noise_model_text(drift) + "\n\n"
        + false_alarm_table(drift),
        "### Drift detection\n\n"
        f"Each cell covers {_runs_per_fault(drift)} "
        "runs at the 5 % per-run false-alarm calibration. Delay is measured from the true onset. "
        "A miss counts as infinite delay, so \"not reached\" means at most half of the runs "
        "alarmed after onset.\n\n" + detection_table(drift, "alpha_0.05"),
        humidity_section(results["humidity"]),
        calibration_section(results["calibration"]),
        "### Throughput\n\n"
        + throughput_table(throughput)
        + f"\n\nEach frame is {throughput['wire_bytes_per_frame']:.0f} bytes on the wire. "
        "Computed, not measured: a 115200 baud UART carries at most "
        f"{computed['uart_115200_max_frames_per_s']:.0f} frames/s, and a scan of "
        f"{computed['conversions_per_scan']} conversions takes "
        f"{computed['scan_time_s_at_20_sps_adc']:.1f} s on a 20 samples/s ADC.",
    ]
    if results_dir is not None:
        sections.append(earlier_designs_section(results_dir))
    return "\n\n".join(sections)


def update_readme(results: dict[str, Any], readme: Path) -> None:
    text = readme.read_text()
    start = text.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = text.index(END_MARKER)
    results_dir = readme.parent / "results"
    readme.write_text(text[:start] + "\n" + render(results, results_dir) + "\n" + text[end:])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    update_readme(json.loads((root / "results" / "results.json").read_text()), root / "README.md")
    sys.exit(0)
