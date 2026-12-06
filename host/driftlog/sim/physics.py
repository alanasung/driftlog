"""Physical model of the measurement chain, producing ADC codes for the firmware core.

Nuisance parameters are drawn per run from the seed. They were fixed before any detector
results were examined and are listed in the README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from driftlog.calibration import cvd_resistance
from driftlog.humidity import CRC8_TABLE, MAGNUS_B, MAGNUS_C_DEGC
from driftlog.pipeline import REFERENCE_RESISTOR_OHM

FloatArray = NDArray[np.float64]

ADC_REFERENCE_V = 2.5
ADC_GAIN = 8.0
ADC_FULL_SCALE_COUNTS = 2**23 - 1
VOLTS_PER_COUNT = ADC_REFERENCE_V / ADC_GAIN / 2**23
ADC_NOISE_RMS_V = 0.6e-6
SETTLING_FRACTION = 0.02

EXCITATION_A = 1.0e-3
EXCITATION_TEMPCO_PER_K = 20e-6
REFERENCE_TEMPCO_PER_K = 5e-6
SENSOR_R0_TOLERANCE_OHM = 0.06
DISSIPATION_W_PER_K = 2.5e-3
DISSIPATION_SPREAD = 0.10
THERMAL_EMF_RMS_V = 2.0e-6

# Humidity sensor in the room air. Noise and accuracy are typical SHT4x datasheet figures,
# assumed rather than measured; the dew point model is invented for the simulation.
DEW_POINT_C = 8.0
DEW_POINT_WANDER_K = 0.8
DEW_POINT_CORRELATION_S = 6.0 * 3600.0
HUMIDITY_NOISE_RMS_PERCENT = 0.08
HUMIDITY_OFFSET_PERCENT = 1.8
AIR_NOISE_RMS_K = 0.04
AIR_OFFSET_K = 0.2
HUMIDITY_REPLY_BYTES = 7


@dataclass(frozen=True, slots=True)
class ScanLayout:
    """Order of conversions requested by the firmware's scan engine."""

    phases: int = 4
    inputs: int = 3
    settle_discards: int = 1
    oversample: int = 4
    humidity: bool = True

    @property
    def conversions_per_input(self) -> int:
        return self.settle_discards + self.oversample

    @property
    def conversions_per_scan(self) -> int:
        return self.phases * self.inputs * self.conversions_per_input


# +1 for the phases where the excitation runs forward, matching the core's + - - + sequence.
PHASE_SIGNS = np.array([1.0, -1.0, -1.0, 1.0])


@dataclass(frozen=True, slots=True)
class Scenario:
    hours: float = 72.0
    scan_period_s: float = 10.0
    drift_rate_k_per_h: float = 0.0
    step_k: float = 0.0
    common_mode_rate_k_per_h: float = 0.0
    onset_s: float = math.inf
    humidity_no_response_rate: float = 1e-3
    humidity_bit_flip_rate: float = 1e-3

    @property
    def scans(self) -> int:
        return int(self.hours * 3600.0 / self.scan_period_s)


@dataclass(frozen=True, slots=True)
class SimulatedRun:
    stimulus: bytes
    t_s: FloatArray
    true_temperature_c: FloatArray
    injected_drift_k: FloatArray
    air: SimulatedAir | None = None


@dataclass(frozen=True, slots=True)
class SimulatedAir:
    """What the humidity sensor was exposed to, and which of its replies were damaged."""

    temperature_c: FloatArray
    relative_humidity_percent: FloatArray
    no_response: NDArray[np.bool_]
    bit_flipped: NDArray[np.bool_]


def _ou_process(
    n: int, dt_s: float, tau_s: float, sigma: float, rng: np.random.Generator
) -> FloatArray:
    """Stationary Ornstein-Uhlenbeck process sampled exactly at interval dt_s."""
    phi = math.exp(-dt_s / tau_s)
    innovations = rng.standard_normal(n) * sigma * math.sqrt(1.0 - phi * phi)
    values = np.empty(n)
    state = float(rng.standard_normal()) * sigma
    for i, innovation in enumerate(innovations.tolist()):
        state = phi * state + innovation
        values[i] = state
    return values


def _first_order_lag(signal: FloatArray, dt_s: float, tau_s: float) -> FloatArray:
    alpha = 1.0 - math.exp(-dt_s / tau_s)
    values = np.empty(signal.size)
    state = float(signal[0])
    for i, target in enumerate(signal.tolist()):
        state += alpha * (target - state)
        values[i] = state
    return values


def _ramp(t_s: FloatArray, onset_s: float, rate_k_per_h: float) -> FloatArray:
    return np.maximum(t_s - onset_s, 0.0) / 3600.0 * rate_k_per_h


def simulate(
    scenario: Scenario, seed: int | np.random.SeedSequence, layout: ScanLayout | None = None
) -> SimulatedRun:
    layout = layout or ScanLayout()
    rng = np.random.default_rng(seed)
    n = scenario.scans
    dt = scenario.scan_period_s
    t_s = np.arange(n, dtype=np.float64) * dt

    # Room temperature: a daily cycle plus slower wandering, seen by both sensors.
    phase = rng.uniform(0.0, 2.0 * math.pi)
    ambient_c = (
        22.0
        + 1.5 * np.sin(2.0 * math.pi * t_s / 86400.0 + phase)
        + _ou_process(n, dt, 2.0 * 3600.0, 0.2, rng)
    )

    # Real gradient across the isothermal block, which the detector must not call drift.
    gradient_k = _ou_process(n, dt, 3.0 * 3600.0, 2.0e-3, rng) + 1.0e-3 * np.sin(
        2.0 * math.pi * t_s / 86400.0 + rng.uniform(0.0, 2.0 * math.pi)
    )

    lag_s = rng.uniform(60.0, 120.0, size=2)
    sensor_c = np.stack(
        [
            _first_order_lag(ambient_c + gradient_k / 2.0, dt, float(lag_s[0])),
            _first_order_lag(ambient_c - gradient_k / 2.0, dt, float(lag_s[1])),
        ]
    )

    drift_k = _ramp(t_s, scenario.onset_s, scenario.drift_rate_k_per_h)
    if scenario.step_k != 0.0:
        drift_k = drift_k + np.where(t_s >= scenario.onset_s, scenario.step_k, 0.0)
    common_k = _ramp(t_s, scenario.onset_s, scenario.common_mode_rate_k_per_h)
    apparent_c = sensor_c + common_k + np.stack([drift_k, np.zeros(n)])

    excitation_a = EXCITATION_A * (
        1.0
        + EXCITATION_TEMPCO_PER_K * (ambient_c - 22.0)
        + _ou_process(n, dt, 6.0 * 3600.0, 50e-6, rng)
    )

    # Self-heating raises each sensor above its surroundings by P / dissipation. Slow airflow
    # changes modulate the dissipation constant differently at the two sensors.
    r0_ohm = 100.0 + rng.uniform(-SENSOR_R0_TOLERANCE_OHM, SENSOR_R0_TOLERANCE_OHM, size=2)
    dissipation = DISSIPATION_W_PER_K * (
        1.0 + rng.uniform(-DISSIPATION_SPREAD, DISSIPATION_SPREAD, size=2)
    )
    resistances = np.empty((3, n))
    for sensor in range(2):
        airflow = 1.0 + _ou_process(n, dt, 1.5 * 3600.0, 0.03, rng)
        unheated = cvd_resistance(apparent_c[sensor], float(r0_ohm[sensor]))
        heating_k = excitation_a**2 * unheated / (dissipation[sensor] * airflow)
        resistances[sensor] = cvd_resistance(apparent_c[sensor] + heating_k, float(r0_ohm[sensor]))
    resistances[2] = REFERENCE_RESISTOR_OHM * (
        1.0 + REFERENCE_TEMPCO_PER_K * (ambient_c - 22.0)
    )

    codes = _adc_codes(resistances, excitation_a, n, dt, layout, rng)

    stimulus = np.empty(n, dtype=stimulus_dtype(layout))
    stimulus["t_us"] = np.round(t_s * 1e6).astype(np.uint64)
    stimulus["codes"] = codes.reshape(n, -1)
    air = None
    if layout.humidity:
        # Drawn after everything else, so the temperature channels do not depend on it.
        air, replies = _humidity_replies(ambient_c, scenario, rng)
        stimulus["humidity"] = replies
    return SimulatedRun(stimulus.tobytes(), t_s, sensor_c, drift_k, air)


def stimulus_dtype(layout: ScanLayout) -> np.dtype[np.void]:
    """One stimulus record per scan, in the order the native firmware target reads it."""
    fields: list[tuple[str, str, tuple[int, ...]]] = [
        ("t_us", "<u8", ()),
        ("codes", "<i4", (layout.conversions_per_scan,)),
    ]
    if layout.humidity:
        fields.append(("humidity", "u1", (HUMIDITY_REPLY_BYTES,)))
    return np.dtype(fields)


def relative_humidity(celsius: FloatArray, dew_point_c: FloatArray) -> FloatArray:
    """Magnus relation between air temperature, dew point and relative humidity."""
    exponent = MAGNUS_B * dew_point_c / (MAGNUS_C_DEGC + dew_point_c) - MAGNUS_B * celsius / (
        MAGNUS_C_DEGC + celsius
    )
    result: FloatArray = 100.0 * np.exp(exponent)
    return result


def _crc8(words: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Sensirion CRC-8 of each row of two bytes."""
    table = np.asarray(CRC8_TABLE, dtype=np.uint8)
    crc = table[0xFF ^ words[:, 0]]
    result: NDArray[np.uint8] = table[crc ^ words[:, 1]]
    return result


def _ticks(values: FloatArray, offset: float, span: float) -> NDArray[np.uint8]:
    """Big-endian bytes of the 16-bit ticks the sensor reports for `values`."""
    ticks = np.clip(np.rint((values + offset) / span * 65535.0), 0, 65535).astype(np.uint16)
    return np.stack([ticks >> 8, ticks & 0xFF], axis=1).astype(np.uint8)


def _humidity_replies(
    ambient_c: FloatArray, scenario: Scenario, rng: np.random.Generator
) -> tuple[SimulatedAir, NDArray[np.uint8]]:
    """Replies of the humidity sensor, one per scan: responded:u8 then six SHT4x bytes."""
    n = ambient_c.size
    dt = scenario.scan_period_s
    dew_point_c = DEW_POINT_C + _ou_process(
        n, dt, DEW_POINT_CORRELATION_S, DEW_POINT_WANDER_K, rng
    )
    true_rh = relative_humidity(ambient_c, dew_point_c)

    rh_offset = rng.uniform(-HUMIDITY_OFFSET_PERCENT, HUMIDITY_OFFSET_PERCENT)
    t_offset = rng.uniform(-AIR_OFFSET_K, AIR_OFFSET_K)
    read_rh = true_rh + rh_offset + rng.standard_normal(n) * HUMIDITY_NOISE_RMS_PERCENT
    read_t = ambient_c + t_offset + rng.standard_normal(n) * AIR_NOISE_RMS_K

    temperature_word = _ticks(read_t, 45.0, 175.0)
    humidity_word = _ticks(read_rh, 6.0, 125.0)
    replies = np.empty((n, HUMIDITY_REPLY_BYTES), dtype=np.uint8)
    replies[:, 0] = 1
    replies[:, 1:3] = temperature_word
    replies[:, 3] = _crc8(temperature_word)
    replies[:, 4:6] = humidity_word
    replies[:, 6] = _crc8(humidity_word)

    no_response = rng.random(n) < scenario.humidity_no_response_rate
    replies[no_response, 0] = 0
    bit_flipped = (rng.random(n) < scenario.humidity_bit_flip_rate) & ~no_response
    bits = rng.integers(0, 48, size=n)
    rows = np.flatnonzero(bit_flipped)
    replies[rows, 1 + bits[rows] // 8] ^= (1 << (bits[rows] % 8)).astype(np.uint8)

    air = SimulatedAir(ambient_c, true_rh, no_response, bit_flipped)
    return air, replies


def _adc_codes(
    resistances: FloatArray,
    excitation_a: FloatArray,
    n: int,
    dt_s: float,
    layout: ScanLayout,
    rng: np.random.Generator,
) -> NDArray[np.int32]:
    """Returns codes indexed by (scan, phase, input, conversion)."""
    emf_v = np.stack(
        [_ou_process(n, dt_s, 4.0 * 3600.0, THERMAL_EMF_RMS_V, rng) for _ in range(layout.inputs)]
    )
    signal_v = excitation_a * resistances

    # volts has shape (scan, phase, input).
    volts = (
        signal_v.T[:, np.newaxis, :] * PHASE_SIGNS[np.newaxis, :, np.newaxis]
        + emf_v.T[:, np.newaxis, :]
    )
    per_conversion = np.repeat(volts[:, :, :, np.newaxis], layout.conversions_per_input, axis=3)

    # The first conversion after a mux or polarity change still carries part of the old value.
    sequence = volts.reshape(n, -1)
    previous = np.concatenate([sequence[:, :1], sequence[:, :-1]], axis=1).reshape(volts.shape)
    per_conversion[:, :, :, 0] += SETTLING_FRACTION * (previous - volts)

    noisy = per_conversion + rng.standard_normal(per_conversion.shape) * ADC_NOISE_RMS_V
    counts = np.rint(noisy / VOLTS_PER_COUNT)
    return np.clip(counts, -ADC_FULL_SCALE_COUNTS, ADC_FULL_SCALE_COUNTS).astype(np.int32)
