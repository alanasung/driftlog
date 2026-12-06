"""Conversion for the SHT4x-type digital humidity sensor. The firmware forwards raw ticks.

Constants follow the SHT4x datasheet formulas: T = -45 + 175 S_T / 65535 degC and
RH = -6 + 125 S_RH / 65535 %RH, cropped to 0 to 100 %RH.
"""

from __future__ import annotations

import math

HUMIDITY_OK = 0
HUMIDITY_ABSENT = 1 << 0
HUMIDITY_NO_RESPONSE = 1 << 1
HUMIDITY_CRC_ERROR = 1 << 2

_TICKS = 65535.0
# Magnus coefficients over water, valid from about -45 to 60 degC.
MAGNUS_B = 17.62
MAGNUS_C_DEGC = 243.12


def _build_crc8_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table.append(crc)
    return tuple(table)


CRC8_TABLE = _build_crc8_table()


def sensirion_crc8(data: bytes) -> int:
    """CRC-8 with polynomial 0x31 and initial value 0xFF, as on every Sensirion data word."""
    crc = 0xFF
    for byte in data:
        crc = CRC8_TABLE[crc ^ byte]
    return crc


def ticks_to_celsius(ticks: int) -> float:
    return -45.0 + 175.0 * ticks / _TICKS


def ticks_to_relative_humidity(ticks: int) -> float:
    return min(100.0, max(0.0, -6.0 + 125.0 * ticks / _TICKS))


def celsius_to_ticks(celsius: float) -> int:
    return min(65535, max(0, round((celsius + 45.0) / 175.0 * _TICKS)))


def relative_humidity_to_ticks(percent: float) -> int:
    return min(65535, max(0, round((percent + 6.0) / 125.0 * _TICKS)))


def _magnus_gamma(celsius: float, relative_humidity: float) -> float:
    return math.log(relative_humidity / 100.0) + MAGNUS_B * celsius / (MAGNUS_C_DEGC + celsius)


def dew_point_celsius(celsius: float, relative_humidity: float) -> float:
    """Temperature at which this air would condense on a surface, from the Magnus formula."""
    if relative_humidity <= 0.0:
        return -math.inf
    gamma = _magnus_gamma(celsius, relative_humidity)
    return MAGNUS_C_DEGC * gamma / (MAGNUS_B - gamma)


def relative_humidity_at(celsius: float, dew_point: float) -> float:
    """Relative humidity of air at `celsius` whose dew point is `dew_point`."""
    exponent = MAGNUS_B * dew_point / (MAGNUS_C_DEGC + dew_point) - MAGNUS_B * celsius / (
        MAGNUS_C_DEGC + celsius
    )
    return 100.0 * math.exp(exponent)
