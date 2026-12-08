from __future__ import annotations

import json
import math
import sqlite3
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from driftlog.calibration import CallendarVanDusen
from driftlog.cli import build_cusum, calibrated_block_threshold, calibrated_cusum
from driftlog.drift import BlockThresholdDetector
from driftlog.panel import SERIES, Acquisition, PanelDetector, PanelServer, PanelSource
from driftlog.pipeline import Monitor
from driftlog.sim.harness import stream_firmware
from driftlog.sim.line import LineConfig
from driftlog.sim.physics import Scenario, simulate

DECIMATION = 6


def make_acquisition(scenario: Scenario, line: LineConfig, log_dir: Path) -> Acquisition:
    run = simulate(scenario, 7)
    source = PanelSource(
        chunks=stream_firmware(run.stimulus),
        line=line,
        seed=8,
        scans_per_second=None,
        simulated=True,
    )
    block_threshold, block_scale_k = calibrated_block_threshold()
    detectors: dict[str, PanelDetector] = {
        "CUSUM": build_cusum(calibrated_cusum()[0]),
        "Block threshold": BlockThresholdDetector(block_threshold, fixed_scale_k=block_scale_k),
    }
    monitor = Monitor([CallendarVanDusen(), CallendarVanDusen()])
    return Acquisition(monitor, detectors, source, log_dir, decimation=DECIMATION)


@pytest.fixture
def serve() -> Iterator[Any]:
    servers: list[PanelServer] = []

    def start(acquisition: Acquisition) -> str:
        server = PanelServer(acquisition, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.url

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def post(url: str, body: bytes) -> tuple[int, Any]:
    request = urllib.request.Request(url, data=body, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def state(base: str, since: int = 0) -> dict[str, Any]:
    status, body = get(f"{base}api/state?since={since}")
    assert status == 200
    result: dict[str, Any] = json.loads(body, parse_constant=pytest.fail)
    return result


def test_state_endpoint_and_logging_over_a_clean_link(serve: Any, tmp_path: Path) -> None:
    scenario = Scenario(hours=2.0)
    acquisition = make_acquisition(scenario, LineConfig(), tmp_path)
    base = serve(acquisition)

    status, logging = post(f"{base}api/logging", b'{"enabled": true}')
    assert status == 200 and logging["enabled"] and logging["rows"] == 0
    acquisition.start()
    assert acquisition.wait_until_finished(60.0)

    snapshot = state(base)
    assert snapshot["simulated"] and snapshot["finished"] and snapshot["error"] is None
    assert snapshot["samples"] == scenario.scans
    history = snapshot["history"]
    assert set(history) == set(SERIES)
    assert all(len(history[name]) == scenario.scans // DECIMATION for name in SERIES)
    assert snapshot["next"] == scenario.scans // DECIMATION
    assert history["t_h"] == sorted(history["t_h"])

    latest = {entry["name"]: entry for entry in snapshot["latest"]}
    assert latest["Sensor"]["unit"] == "degC" and latest["Residual"]["unit"] == "mK"
    assert latest["Relative humidity"]["unit"] == "%RH"
    assert 15.0 < latest["Sensor"]["value"] < 30.0
    assert latest["Run time"]["value"] == pytest.approx(2.0, abs=0.01)

    # Two hours is inside the 12 h training window, so neither detector is armed yet.
    assert [(d["name"], d["state"]) for d in snapshot["detectors"]] == [
        ("CUSUM", "training"),
        ("Block threshold", "training"),
    ]
    link = snapshot["link"]
    assert link["frames_accepted"] == scenario.scans
    assert link["frames_missing"] == link["crc_rejects"] == link["corrupt_segments"] == 0

    status, logging = post(f"{base}api/logging", b'{"enabled": false}')
    assert status == 200 and not logging["enabled"]
    assert logging["rows"] == scenario.scans
    with sqlite3.connect(logging["path"]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == scenario.scans
        assert connection.execute("SELECT COUNT(*) FROM link_stats").fetchone()[0] == 1


def test_since_returns_only_new_points(serve: Any, tmp_path: Path) -> None:
    acquisition = make_acquisition(Scenario(hours=1.0), LineConfig(), tmp_path)
    base = serve(acquisition)
    acquisition.start()
    assert acquisition.wait_until_finished(60.0)
    full = state(base)
    tail = state(base, full["next"] - 5)
    assert tail["history"]["t_h"] == full["history"]["t_h"][-5:]
    assert state(base, full["next"])["history"]["t_h"] == []


def test_line_faults_appear_in_link_health(serve: Any, tmp_path: Path) -> None:
    acquisition = make_acquisition(Scenario(hours=2.0), LineConfig(bit_error_rate=1e-3), tmp_path)
    base = serve(acquisition)
    acquisition.start()
    assert acquisition.wait_until_finished(60.0)
    snapshot = state(base)
    link = snapshot["link"]
    assert link["crc_rejects"] > 0 and link["frames_missing"] > 0
    assert 0.0 < link["loss_percent"] < 100.0
    assert snapshot["samples"] == link["frames_accepted"]
    # A rejected humidity or temperature word must reach the page as null, never NaN.
    for values in snapshot["history"].values():
        assert all(v is None or math.isfinite(v) for v in values)


def test_injected_drift_lights_the_alarm_indicators(serve: Any, tmp_path: Path) -> None:
    scenario = Scenario(hours=24.0, drift_rate_k_per_h=0.02, onset_s=14.0 * 3600.0)
    acquisition = make_acquisition(scenario, LineConfig(), tmp_path)
    base = serve(acquisition)
    acquisition.start()
    assert acquisition.wait_until_finished(120.0)
    for detector in state(base)["detectors"]:
        assert detector["state"] == "alarm"
        assert detector["alarm_t_h"] > 14.0
        assert detector["statistic"] > detector["threshold"]


def test_page_and_bad_requests(serve: Any, tmp_path: Path) -> None:
    base = serve(make_acquisition(Scenario(hours=0.1), LineConfig(), tmp_path))
    status, page = get(base)
    assert status == 200 and b"<canvas" in page
    assert b"://" not in page, "the page must not load anything from another host"
    assert get(f"{base}api/state?since=abc")[0] == 400
    assert get(f"{base}nothing")[0] == 404
    assert post(f"{base}api/logging", b'{"enabled": "yes"}')[0] == 400
    assert post(f"{base}api/logging", b"not json")[0] == 400
    assert post(f"{base}api/other", b"{}")[0] == 404
