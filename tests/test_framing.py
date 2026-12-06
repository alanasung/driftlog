from __future__ import annotations

import struct

import pytest

from driftlog.decoder import StreamDecoder
from driftlog.framing import (
    CobsError,
    CrcError,
    LengthError,
    VersionError,
    cobs_decode,
    crc16_ccitt,
    parse_payload,
)


def cobs_encode(data: bytes) -> bytes:
    out = bytearray([0])
    code_index = 0
    code = 1
    for position, byte in enumerate(data):
        if byte == 0:
            out[code_index] = code
            code_index = len(out)
            out.append(0)
            code = 1
            continue
        out.append(byte)
        code += 1
        if code == 0xFF and position + 1 < len(data):
            out[code_index] = code
            code_index = len(out)
            out.append(0)
            code = 1
    out[code_index] = code
    return bytes(out)


def payload(seq: int = 0, boot_id: int = 1, version: int = 2, channels: int = 2) -> bytes:
    body = struct.pack("<BHIQiB", version, boot_id, seq, seq * 10_000_000, 5_000_000, channels)
    for index in range(channels):
        body += struct.pack("<iB", (1 << 23) + index, 0)
    body += struct.pack("<BHH", 0, 0x6666, 0x8001)
    return body + crc16_ccitt(body).to_bytes(2, "little")


def wire(seq: int = 0, boot_id: int = 1) -> bytes:
    return cobs_encode(payload(seq, boot_id)) + b"\x00"


def test_crc_matches_published_check_value() -> None:
    assert crc16_ccitt(b"123456789") == 0x29B1


@pytest.mark.parametrize(
    ("encoded", "decoded"),
    [
        (b"\x01\x01", b"\x00"),
        (b"\x03\x11\x22\x02\x33", b"\x11\x22\x00\x33"),
        (b"\x02\x11\x01\x01\x01", b"\x11\x00\x00\x00"),
    ],
)
def test_cobs_decodes_published_vectors(encoded: bytes, decoded: bytes) -> None:
    assert cobs_decode(encoded) == decoded


def test_cobs_full_block_has_no_implicit_zero() -> None:
    data = bytes(range(1, 255))
    assert cobs_decode(b"\xff" + data) == data


def test_cobs_rejects_overrun_and_embedded_zero() -> None:
    with pytest.raises(CobsError):
        cobs_decode(b"\x05\x11")
    with pytest.raises(CobsError):
        cobs_decode(b"\x01\x00")


def test_parse_rejects_each_malformation() -> None:
    good = bytearray(payload())
    good[9] ^= 0x40
    with pytest.raises(CrcError):
        parse_payload(bytes(good))
    with pytest.raises(LengthError):
        parse_payload(b"\x01\x02")
    with pytest.raises(VersionError):
        parse_payload(payload(version=9))

    body = payload()[:-2] + b"\x00"
    with pytest.raises(LengthError):
        parse_payload(body + crc16_ccitt(body).to_bytes(2, "little"))


def test_ratio_is_scaled_from_q24() -> None:
    frame = parse_payload(payload(seq=3))
    assert frame.seq == 3
    assert frame.channels[0].ratio == 0.5


def test_humidity_block_follows_the_channels() -> None:
    frame = parse_payload(payload())
    assert frame.humidity.status == 0
    assert frame.humidity.temperature_ticks == 0x6666
    assert frame.humidity.humidity_ticks == 0x8001


def test_version_one_frames_are_rejected() -> None:
    body = struct.pack("<BHIQiB", 1, 1, 0, 0, 5_000_000, 0)
    with pytest.raises(VersionError):
        parse_payload(body + crc16_ccitt(body).to_bytes(2, "little"))


def test_decoder_result_does_not_depend_on_chunking() -> None:
    stream = b"".join(wire(seq) for seq in range(50))
    whole = StreamDecoder()
    assert len(whole.feed(stream)) == 50

    split = StreamDecoder()
    frames = [frame for byte in stream for frame in split.feed(bytes([byte]))]
    assert [frame.seq for frame in frames] == list(range(50))
    assert split.stats == whole.stats


def test_decoder_counts_gap_size() -> None:
    decoder = StreamDecoder()
    decoder.feed(wire(0) + wire(1) + wire(5) + wire(6) + wire(9))
    assert decoder.stats.frames_accepted == 5
    assert decoder.stats.gap_events == 2
    assert decoder.stats.frames_missing == 5


def test_decoder_handles_sequence_wraparound() -> None:
    decoder = StreamDecoder()
    frames = decoder.feed(wire(0xFFFFFFFE) + wire(0xFFFFFFFF) + wire(0) + wire(2))
    assert len(frames) == 4
    assert decoder.stats.frames_missing == 1
    assert decoder.stats.stale_frames == 0


def test_decoder_drops_duplicates_and_stale_frames() -> None:
    decoder = StreamDecoder()
    frames = decoder.feed(wire(10) + wire(11) + wire(11) + wire(4) + wire(12))
    assert [frame.seq for frame in frames] == [10, 11, 12]
    assert decoder.stats.duplicates == 1
    assert decoder.stats.stale_frames == 1
    assert decoder.stats.frames_missing == 0


def test_restart_is_not_counted_as_a_gap() -> None:
    decoder = StreamDecoder()
    frames = decoder.feed(wire(500, boot_id=1) + wire(0, boot_id=2) + wire(1, boot_id=2))
    assert len(frames) == 3
    assert decoder.stats.restarts == 1
    assert decoder.stats.frames_missing == 0


def test_corrupted_frame_costs_only_that_frame() -> None:
    corrupted = bytearray(wire(1))
    corrupted[6] ^= 0x10
    decoder = StreamDecoder()
    frames = decoder.feed(wire(0) + bytes(corrupted) + wire(2))
    assert [frame.seq for frame in frames] == [0, 2]
    assert decoder.stats.corrupt_segments == 1
    assert decoder.stats.frames_missing == 1


def test_endless_noise_does_not_grow_the_buffer() -> None:
    decoder = StreamDecoder()
    decoder.feed(b"\x55" * 100_000)
    assert decoder.pending_bytes < 100
    frames = decoder.feed(b"\x00" + wire(0))
    assert len(frames) == 1
    assert decoder.stats.oversized_segments == 1


def test_every_byte_is_accounted_for() -> None:
    noise = b"\x13\x37\x00\x00\xff\xff\x00" + b"\x7a" * 300 + b"\x00"
    stream = wire(0) + noise + wire(1) + wire(1) + b"\x09\x09"
    decoder = StreamDecoder()
    decoder.feed(stream)
    stats = decoder.stats
    assert stats.bytes_in == len(stream)
    assert stats.bytes_in == stats.bytes_accepted + stats.bytes_discarded + decoder.pending_bytes
