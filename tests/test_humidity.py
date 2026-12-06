from __future__ import annotations

import math
import sqlite3
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from driftlog.calibration import KELVIN_OFFSET, CallendarVanDusen
from driftlog.decoder import DecoderStats
from driftlog.drift import CusumDetector
from driftlog.humidity import (
    HUMIDITY_CRC_ERROR,
    HUMIDITY_NO_RESPONSE,
    celsius_to_ticks,
    dew_point_celsius,
    relative_humidity_at,
    relative_humidity_to_ticks,
    sensirion_crc8,
    ticks_to_celsius,
    ticks_to_relative_humidity,
)
from driftlog.pipeline import Monitor
from driftlog.readout import render_panel
from driftlog.sim.harness import run_firmware
from driftlog.sim.physics import Scenario, relative_humidity, simulate
from driftlog.store import SampleStore


def monitor(store: SampleStore | None = None) -> Monitor:
    return Monitor([CallendarVanDusen(), CallendarVanDusen()], store=store)


def test_crc_matches_the_datasheet_example() -> None:
    assert sensirion_crc8(b"\xbe\xef") == 0x92


def test_ticks_round_trip_within_one_tick() -> None:
    for celsius in (-40.0, 0.0, 22.37, 120.0):
        assert ticks_to_celsius(celsius_to_ticks(celsius)) == pytest.approx(celsius, abs=0.0014)
    for percent in (0.5, 41.2, 99.0):
        back = ticks_to_relative_humidity(relative_humidity_to_ticks(percent))
        assert back == pytest.approx(percent, abs=0.001)


def test_relative_humidity_is_cropped_to_physical_range() -> None:
    assert ticks_to_relative_humidity(0) == 0.0
    assert ticks_to_relative_humidity(65535) == 100.0


def test_dew_point_matches_a_worked_value_and_inverts() -> None:
    # Magnus with b = 17.62, c = 243.12 degC gives 9.26 degC for 20 degC at 50 %RH.
    assert dew_point_celsius(20.0, 50.0) == pytest.approx(9.26, abs=0.01)
    assert dew_point_celsius(15.0, 100.0) == pytest.approx(15.0, abs=1e-9)
    assert relative_humidity_at(20.0, dew_point_celsius(20.0, 37.0)) == pytest.approx(37.0)
    simulated = relative_humidity(np.array([20.0]), np.array([dew_point_celsius(20.0, 37.0)]))
    assert float(simulated[0]) == pytest.approx(37.0)


def test_warmer_air_at_the_same_dew_point_is_drier() -> None:
    values = relative_humidity(np.array([18.0, 22.0, 26.0]), np.full(3, 8.0))
    assert values[0] > values[1] > values[2]


def test_humidity_survives_the_firmware_and_damaged_replies_are_flagged() -> None:
    scenario = Scenario(hours=6.0, humidity_no_response_rate=0.01, humidity_bit_flip_rate=0.02)
    run = simulate(scenario, 31)
    assert run.air is not None
    samples = monitor().feed(run_firmware(run.stimulus))
    assert len(samples) == scenario.scans

    damaged = run.air.no_response | run.air.bit_flipped
    assert damaged.sum() > 30
    flagged = np.array([math.isnan(s.relative_humidity_percent) for s in samples])
    assert np.array_equal(flagged, damaged)
    statuses = {s.frame.humidity.status for s, bad in zip(samples, damaged, strict=True) if bad}
    assert statuses == {HUMIDITY_NO_RESPONSE, HUMIDITY_CRC_ERROR}

    good = ~damaged
    rh_error = np.array([s.relative_humidity_percent for s in samples])[good] - (
        run.air.relative_humidity_percent[good]
    )
    air_error = np.array([s.air_temperature_k - KELVIN_OFFSET for s in samples])[good] - (
        run.air.temperature_c[good]
    )
    # A fixed per-run calibration offset plus white noise and 16-bit quantization.
    assert abs(float(rh_error.mean())) <= 1.8
    assert float(rh_error.std()) == pytest.approx(0.08, rel=0.1)
    assert abs(float(air_error.mean())) <= 0.2
    assert float(air_error.std()) == pytest.approx(0.04, rel=0.1)


def test_temperature_channels_do_not_depend_on_the_humidity_model() -> None:
    plain = simulate(Scenario(hours=1.0, humidity_bit_flip_rate=0.0), 32)
    faulty = simulate(Scenario(hours=1.0, humidity_bit_flip_rate=0.5), 32)
    a = monitor().feed(run_firmware(plain.stimulus))
    b = monitor().feed(run_firmware(faulty.stimulus))
    assert [s.temperatures_k for s in a] == [s.temperatures_k for s in b]


def test_store_keeps_humidity(tmp_path: Path) -> None:
    path = tmp_path / "air.sqlite"
    store = SampleStore(path)
    monitor(store).feed(run_firmware(simulate(Scenario(hours=0.5), 33).stimulus))
    store.close()
    with sqlite3.connect(path) as connection:
        low, high, statuses = connection.execute(
            "SELECT MIN(relative_humidity_percent), MAX(relative_humidity_percent),"
            " COUNT(DISTINCT humidity_status) FROM samples"
        ).fetchone()
    assert 10.0 < low <= high < 90.0
    assert statuses >= 1


def test_panel_shows_dew_point_or_fault() -> None:
    scenario = Scenario(hours=0.5, humidity_no_response_rate=0.2)
    samples = monitor().feed(run_firmware(simulate(scenario, 34).stimulus))
    detector = CusumDetector(threshold=8.0)
    good = next(s for s in samples if not math.isnan(s.relative_humidity_percent))
    bad = next(s for s in samples if math.isnan(s.relative_humidity_percent))
    assert "dew point" in render_panel(good, DecoderStats(), detector, deque())
    assert "humidity fault" in render_panel(bad, DecoderStats(), detector, deque())
