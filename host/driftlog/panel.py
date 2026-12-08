"""Live front panel: an acquisition thread plus a small local HTTP server.

The server binds to localhost and uses only the standard library. The page (`panel.html`) has
no external dependencies and polls `/api/state` for new points; `POST /api/logging` starts and
stops SQLite logging without interrupting acquisition.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

import numpy as np

from driftlog.calibration import KELVIN_OFFSET
from driftlog.drift import Alarm, Baseline
from driftlog.humidity import dew_point_celsius
from driftlog.pipeline import Monitor, ProcessedSample
from driftlog.sim.line import LineConfig, impair
from driftlog.store import SampleStore

PAGE = Path(__file__).with_name("panel.html")
_FRAMES_PER_CHUNK = 8
_WIRE_BYTES_PER_FRAME = 39
SERIES = ("t_h", "sensor_c", "reference_c", "residual_mk", "rh_percent", "air_c", "dew_point_c")


class PanelDetector(Protocol):
    threshold: float
    alarm: Alarm | None

    @property
    def statistic(self) -> float: ...

    @property
    def baseline(self) -> Baseline | None: ...

    def update(
        self, t_s: float, residual_k: float, reference_temperature_k: float
    ) -> Alarm | None: ...


@dataclass(frozen=True, slots=True)
class PanelSource:
    """Byte chunks from the instrument and how fast to replay them (None: as they arrive)."""

    chunks: Generator[bytes]
    line: LineConfig
    seed: int
    scans_per_second: float | None
    simulated: bool


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _celsius(kelvin: float) -> float:
    return kelvin - KELVIN_OFFSET


class Acquisition:
    """Feeds the monitor from a source on a background thread and keeps a decimated history.

    Every public method takes the lock, so the HTTP threads always see a consistent state.
    """

    def __init__(
        self,
        monitor: Monitor,
        detectors: dict[str, PanelDetector],
        source: PanelSource,
        log_dir: Path,
        decimation: int = 6,
        history_points: int = 3000,
    ) -> None:
        self._monitor = monitor
        self._detectors = detectors
        self._source = source
        self._log_dir = log_dir
        self._decimation = decimation
        self._rng = np.random.default_rng(source.seed)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="acquisition", daemon=True)
        self._history: deque[tuple[int, tuple[float | None, ...]]] = deque(maxlen=history_points)
        self._points = 0
        self._samples = 0
        self._latest: ProcessedSample | None = None
        self._finished = False
        self._error: str | None = None
        self._log_path: Path | None = None
        self._logged_rows = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        self.set_logging(False)

    def wait_until_finished(self, timeout_s: float) -> bool:
        self._thread.join(timeout_s)
        return not self._thread.is_alive()

    def _run(self) -> None:
        pause_s = (
            _FRAMES_PER_CHUNK / self._source.scans_per_second
            if self._source.scans_per_second
            else 0.0
        )
        chunk_bytes = _FRAMES_PER_CHUNK * _WIRE_BYTES_PER_FRAME
        try:
            with contextlib.closing(self._source.chunks) as chunks:
                pending = bytearray()
                for chunk in chunks:
                    pending += chunk
                    while len(pending) >= chunk_bytes and not self._stop.is_set():
                        self._ingest(bytes(pending[:chunk_bytes]))
                        del pending[:chunk_bytes]
                        self._stop.wait(pause_s)
                    if self._stop.is_set():
                        return
                self._ingest(bytes(pending))
        except Exception as error:  # Shown on the panel rather than lost in a thread.
            with self._lock:
                self._error = f"{type(error).__name__}: {error}"
        finally:
            with self._lock:
                self._finished = True

    def _ingest(self, data: bytes) -> None:
        received = impair(data, self._source.line, self._rng)
        with self._lock:
            for sample in self._monitor.feed(received):
                self._record(sample)

    def _record(self, sample: ProcessedSample) -> None:
        if self._monitor.store is not None:
            self._logged_rows += 1
        if not math.isnan(sample.residual_k):
            t_s = sample.frame.t_us / 1e6
            for detector in self._detectors.values():
                detector.update(t_s, sample.residual_k, sample.temperatures_k[1])
        self._latest = sample
        self._samples += 1
        if self._samples % self._decimation:
            return
        air_c = _celsius(sample.air_temperature_k)
        rh = sample.relative_humidity_percent
        dew_point = dew_point_celsius(air_c, rh) if math.isfinite(rh) else math.nan
        values = (
            sample.frame.t_us / 3.6e9,
            _celsius(sample.temperatures_k[0]),
            _celsius(sample.temperatures_k[1]),
            sample.residual_k * 1e3,
            rh,
            air_c,
            dew_point,
        )
        self._points += 1
        self._history.append((self._points, tuple(_finite(v) for v in values)))

    def set_logging(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            store = self._monitor.store
            if enabled and store is None:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                self._log_path = self._log_dir / f"driftlog-{stamp}.sqlite"
                self._logged_rows = 0
                # Opened on an HTTP thread and written on the acquisition thread, always under
                # self._lock.
                self._monitor.store = SampleStore(self._log_path, check_same_thread=False)
            elif not enabled and store is not None:
                store.add_link_stats(int(time.time() * 1e6), self._monitor.decoder.stats.as_dict())
                store.close()
                self._monitor.store = None
            return self._logging_state()

    def _logging_state(self) -> dict[str, Any]:
        return {
            "enabled": self._monitor.store is not None,
            "path": None if self._log_path is None else str(self._log_path),
            "rows": self._logged_rows,
        }

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            new = [values for index, values in self._history if index > since]
            columns = {name: [row[i] for row in new] for i, name in enumerate(SERIES)}
            return {
                "simulated": self._source.simulated,
                "finished": self._finished,
                "error": self._error,
                "samples": self._samples,
                "next": self._points,
                "history": columns,
                "latest": self._latest_values(),
                "detectors": [
                    _detector_state(name, detector) for name, detector in self._detectors.items()
                ],
                "link": self._link_state(),
                "logging": self._logging_state(),
            }

    def _latest_values(self) -> list[dict[str, Any]]:
        sample = self._latest
        if sample is None:
            return []
        air_c = _celsius(sample.air_temperature_k)
        rh = sample.relative_humidity_percent
        dew_point = dew_point_celsius(air_c, rh) if math.isfinite(rh) else math.nan
        readings = [
            ("Sensor", _celsius(sample.temperatures_k[0]), "degC", 3),
            ("Reference", _celsius(sample.temperatures_k[1]), "degC", 3),
            ("Sensor R", sample.resistances_ohm[0], "ohm", 3),
            ("Reference R", sample.resistances_ohm[1], "ohm", 3),
            ("Residual", sample.residual_k * 1e3, "mK", 2),
            ("Relative humidity", rh, "%RH", 2),
            ("Air", air_c, "degC", 2),
            ("Dew point", dew_point, "degC", 2),
        ]
        values: list[dict[str, Any]] = [
            {"name": name, "value": _finite(value), "unit": unit, "digits": digits}
            for name, value, unit, digits in readings
        ]
        values.append(
            {"name": "Run time", "value": sample.frame.t_us / 3.6e9, "unit": "h", "digits": 2}
        )
        return values

    def _link_state(self) -> dict[str, Any]:
        stats = self._monitor.decoder.stats
        seen = stats.frames_accepted + stats.frames_missing
        return {
            "frames_accepted": stats.frames_accepted,
            "frames_missing": stats.frames_missing,
            "loss_percent": stats.frames_missing / seen * 100.0 if seen else 0.0,
            "crc_rejects": stats.bad_crc,
            "corrupt_segments": stats.corrupt_segments,
            "bytes_discarded": stats.bytes_discarded,
            "restarts": stats.restarts,
        }


def _detector_state(name: str, detector: PanelDetector) -> dict[str, Any]:
    alarm = detector.alarm
    if alarm is not None:
        state = "alarm"
    elif detector.baseline is None:
        state = "training"
    else:
        state = "armed"
    onset = None if alarm is None or alarm.onset_estimate_s is None else alarm.onset_estimate_s
    return {
        "name": name,
        "state": state,
        "statistic": detector.statistic,
        "threshold": detector.threshold,
        "alarm_t_h": None if alarm is None else alarm.t_s / 3600.0,
        "onset_h": None if onset is None else onset / 3600.0,
    }


class PanelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, acquisition: Acquisition, host: str = "127.0.0.1", port: int = 0) -> None:
        super().__init__((host, port), _Handler)
        self.acquisition = acquisition

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}/"


class _Handler(BaseHTTPRequestHandler):
    server: PanelServer

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            try:
                since = int(parse_qs(url.query).get("since", ["0"])[0])
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "since must be an integer"})
                return
            self._send_json(HTTPStatus.OK, self.server.acquisition.snapshot(since))
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/logging":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            enabled = json.loads(self.rfile.read(length))["enabled"]
        except (ValueError, KeyError, TypeError):
            enabled = None
        if not isinstance(enabled, bool):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": 'expected {"enabled": true|false}'})
            return
        self._send_json(HTTPStatus.OK, self.server.acquisition.set_logging(enabled))

    def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        # allow_nan=False makes a stray NaN fail here rather than in the browser's JSON parser.
        payload = json.dumps(body, allow_nan=False).encode()
        self._send(status, payload, "application/json")

    def _send(self, status: HTTPStatus, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def serve(server: PanelServer, acquisition: Acquisition) -> None:
    """Runs until interrupted, then stops acquisition and closes any open log."""
    acquisition.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        acquisition.stop()
