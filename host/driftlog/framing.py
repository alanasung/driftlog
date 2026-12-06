"""Wire format of a telemetry frame. The firmware counterpart is firmware/core/telemetry.hpp."""

from __future__ import annotations

import struct
from dataclasses import dataclass

TELEMETRY_VERSION = 2
Q24_ONE = 1 << 24
MAX_CHANNELS = 4
MAX_WIRE_BYTES = 20 + 5 * MAX_CHANNELS + 5 + 2 + 2

_HEADER = struct.Struct("<BHIQiB")
_CHANNEL = struct.Struct("<iB")
_HUMIDITY = struct.Struct("<BHH")
_CRC_BYTES = 2

STATUS_OK = 0


def _build_crc_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else crc << 1
        table.append(crc & 0xFFFF)
    return tuple(table)


_CRC_TABLE = _build_crc_table()


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE."""
    crc = 0xFFFF
    table = _CRC_TABLE
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[(crc >> 8) ^ byte]
    return crc


class FrameError(ValueError):
    """Base class for a segment that is not a valid telemetry frame."""


class CobsError(FrameError):
    pass


class CrcError(FrameError):
    pass


class LengthError(FrameError):
    pass


class VersionError(FrameError):
    pass


def cobs_decode(encoded: bytes) -> bytes:
    out = bytearray()
    index = 0
    size = len(encoded)
    while index < size:
        code = encoded[index]
        if code == 0:
            raise CobsError("zero byte inside a COBS segment")
        end = index + code
        if end > size:
            raise CobsError("COBS block overruns the segment")
        out += encoded[index + 1 : end]
        index = end
        if code != 0xFF and index < size:
            out.append(0)
    return bytes(out)


@dataclass(frozen=True, slots=True)
class ChannelReading:
    ratio: float
    status: int


@dataclass(frozen=True, slots=True)
class HumidityReading:
    status: int
    temperature_ticks: int
    humidity_ticks: int


@dataclass(frozen=True, slots=True)
class TelemetryFrame:
    boot_id: int
    seq: int
    t_us: int
    ref_mean_counts: int
    channels: tuple[ChannelReading, ...]
    humidity: HumidityReading


def parse_payload(payload: bytes) -> TelemetryFrame:
    """Validates the CRC and structure of a decoded payload."""
    if len(payload) < _HEADER.size + _CRC_BYTES:
        raise LengthError(f"payload of {len(payload)} bytes is too short")
    body, received_crc = payload[:-_CRC_BYTES], int.from_bytes(payload[-_CRC_BYTES:], "little")
    if crc16_ccitt(body) != received_crc:
        raise CrcError("CRC mismatch")

    version, boot_id, seq, t_us, ref_mean, count = _HEADER.unpack_from(body)
    if version != TELEMETRY_VERSION:
        raise VersionError(f"unsupported telemetry version {version}")
    channels_end = _HEADER.size + count * _CHANNEL.size
    if count > MAX_CHANNELS or len(body) != channels_end + _HUMIDITY.size:
        raise LengthError(f"{len(body)} body bytes do not match {count} channels")

    channels = tuple(
        ChannelReading(ratio / Q24_ONE, status)
        for ratio, status in _CHANNEL.iter_unpack(body[_HEADER.size : channels_end])
    )
    humidity = HumidityReading(*_HUMIDITY.unpack_from(body, channels_end))
    return TelemetryFrame(boot_id, seq, t_us, ref_mean, channels, humidity)
