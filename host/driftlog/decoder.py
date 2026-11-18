"""Streaming frame decoder that accounts for every byte and every missing frame."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from driftlog.framing import (
    MAX_WIRE_BYTES,
    CobsError,
    CrcError,
    LengthError,
    TelemetryFrame,
    VersionError,
    cobs_decode,
    parse_payload,
)

_SEQ_MODULUS = 1 << 32
_SEQ_HALF_RANGE = 1 << 31


@dataclass(slots=True)
class DecoderStats:
    bytes_in: int = 0
    bytes_accepted: int = 0
    bytes_discarded: int = 0
    frames_accepted: int = 0
    empty_segments: int = 0
    bad_cobs: int = 0
    bad_crc: int = 0
    bad_length: int = 0
    bad_version: int = 0
    oversized_segments: int = 0
    duplicates: int = 0
    stale_frames: int = 0
    gap_events: int = 0
    frames_missing: int = 0
    restarts: int = 0

    @property
    def corrupt_segments(self) -> int:
        return (
            self.bad_cobs
            + self.bad_crc
            + self.bad_length
            + self.bad_version
            + self.oversized_segments
        )

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class StreamDecoder:
    """Splits a byte stream on 0x00 delimiters and validates each segment.

    Sequence gaps are counted relative to the first frame seen from each boot, so frames
    lost before the first valid frame, or after the last one, are not visible here.
    """

    def __init__(self) -> None:
        self.stats = DecoderStats()
        self._pending = bytearray()
        self._overflowing = False
        self._boot_id: int | None = None
        self._expected_seq = 0

    @property
    def pending_bytes(self) -> int:
        return len(self._pending)

    def feed(self, data: bytes) -> list[TelemetryFrame]:
        self.stats.bytes_in += len(data)
        frames: list[TelemetryFrame] = []
        segments = data.split(b"\x00")
        for segment in segments[:-1]:
            frame = self._finish_segment(segment)
            if frame is not None:
                frames.append(frame)
        self._extend_pending(segments[-1])
        return frames

    def _extend_pending(self, tail: bytes) -> None:
        self._pending += tail
        if len(self._pending) > MAX_WIRE_BYTES:
            # No valid frame is this long: drop now so a dead delimiter cannot grow memory.
            self.stats.bytes_discarded += len(self._pending)
            self._pending.clear()
            self._overflowing = True

    def _finish_segment(self, tail: bytes) -> TelemetryFrame | None:
        wire_length = len(self._pending) + len(tail) + 1
        segment = bytes(self._pending) + tail
        self._pending.clear()

        if self._overflowing or wire_length > MAX_WIRE_BYTES:
            self._overflowing = False
            self.stats.oversized_segments += 1
            self.stats.bytes_discarded += wire_length
            return None
        if not segment:
            self.stats.empty_segments += 1
            self.stats.bytes_discarded += 1
            return None

        try:
            frame = parse_payload(cobs_decode(segment))
        except (CobsError, CrcError, LengthError, VersionError) as error:
            self._count_rejection(error)
            self.stats.bytes_discarded += wire_length
            return None

        if not self._admit_sequence(frame):
            self.stats.bytes_discarded += wire_length
            return None
        self.stats.frames_accepted += 1
        self.stats.bytes_accepted += wire_length
        return frame

    def _count_rejection(self, error: Exception) -> None:
        if isinstance(error, CobsError):
            self.stats.bad_cobs += 1
        elif isinstance(error, CrcError):
            self.stats.bad_crc += 1
        elif isinstance(error, VersionError):
            self.stats.bad_version += 1
        else:
            self.stats.bad_length += 1

    def _admit_sequence(self, frame: TelemetryFrame) -> bool:
        if self._boot_id != frame.boot_id:
            if self._boot_id is not None:
                self.stats.restarts += 1
            self._boot_id = frame.boot_id
            self._expected_seq = (frame.seq + 1) % _SEQ_MODULUS
            return True

        ahead = (frame.seq - self._expected_seq) % _SEQ_MODULUS
        if ahead >= _SEQ_HALF_RANGE:
            if (frame.seq + 1) % _SEQ_MODULUS == self._expected_seq:
                self.stats.duplicates += 1
            else:
                self.stats.stale_frames += 1
            return False
        if ahead > 0:
            self.stats.gap_events += 1
            self.stats.frames_missing += ahead
        self._expected_seq = (frame.seq + 1) % _SEQ_MODULUS
        return True
