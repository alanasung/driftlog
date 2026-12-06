"""Connects the decoder, calibration, drift detector and store into one online path."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from driftlog.calibration import KELVIN_OFFSET, Calibration
from driftlog.decoder import StreamDecoder
from driftlog.drift import Alarm, DriftDetector
from driftlog.framing import STATUS_OK, TelemetryFrame
from driftlog.humidity import HUMIDITY_OK, ticks_to_celsius, ticks_to_relative_humidity
from driftlog.store import SampleStore

REFERENCE_RESISTOR_OHM = 200.0


@dataclass(frozen=True, slots=True)
class ProcessedSample:
    frame: TelemetryFrame
    resistances_ohm: tuple[float, ...]
    temperatures_k: tuple[float, ...]
    residual_k: float
    relative_humidity_percent: float
    air_temperature_k: float
    alarm: Alarm | None


class Monitor:
    """Turns raw link bytes into calibrated samples.

    Channel 0 is the sensor being watched and channel 1 is the co-located reference. The
    humidity sensor's own temperature is reported separately and is not used by the detector.
    """

    def __init__(
        self,
        calibrations: Sequence[Calibration],
        detector: DriftDetector | None = None,
        store: SampleStore | None = None,
        reference_ohm: float = REFERENCE_RESISTOR_OHM,
    ) -> None:
        self.decoder = StreamDecoder()
        self.detector = detector
        self.store = store
        self._calibrations = calibrations
        self._reference_ohm = reference_ohm

    def feed(self, data: bytes) -> list[ProcessedSample]:
        return [self._process(frame) for frame in self.decoder.feed(data)]

    def _process(self, frame: TelemetryFrame) -> ProcessedSample:
        resistances = tuple(
            channel.ratio * self._reference_ohm if channel.status == STATUS_OK else math.nan
            for channel in frame.channels
        )
        temperatures = tuple(
            calibration.to_kelvin(resistance) if not math.isnan(resistance) else math.nan
            for calibration, resistance in zip(self._calibrations, resistances, strict=True)
        )
        residual = temperatures[0] - temperatures[1] if len(temperatures) >= 2 else math.nan
        humidity_ok = frame.humidity.status == HUMIDITY_OK
        relative_humidity = (
            ticks_to_relative_humidity(frame.humidity.humidity_ticks) if humidity_ok else math.nan
        )
        air_temperature = (
            ticks_to_celsius(frame.humidity.temperature_ticks) + KELVIN_OFFSET
            if humidity_ok
            else math.nan
        )

        alarm = None
        if self.detector is not None and not math.isnan(residual):
            alarm = self.detector.update(frame.t_us / 1e6, residual, temperatures[1])
        if self.store is not None:
            self._persist(frame, resistances, temperatures, relative_humidity, air_temperature)
            if alarm is not None:
                self.store.add_alarm(alarm)
        return ProcessedSample(
            frame, resistances, temperatures, residual, relative_humidity, air_temperature, alarm
        )

    def _persist(
        self,
        frame: TelemetryFrame,
        resistances: tuple[float, ...],
        temperatures: tuple[float, ...],
        relative_humidity: float,
        air_temperature: float,
    ) -> None:
        assert self.store is not None
        self.store.add_sample(
            (
                frame.boot_id,
                frame.seq,
                frame.t_us,
                _nullable(resistances[0]),
                _nullable(resistances[1]),
                _nullable(temperatures[0]),
                _nullable(temperatures[1]),
                frame.channels[0].status,
                frame.channels[1].status,
                _nullable(relative_humidity),
                _nullable(air_temperature),
                frame.humidity.status,
            )
        )


def _nullable(value: float) -> float | None:
    return None if math.isnan(value) else value
