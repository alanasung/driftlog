"""Impairments applied to the serial byte stream between firmware and host."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LineConfig:
    bit_error_rate: float = 0.0
    burst_rate_per_byte: float = 0.0
    burst_mean_bytes: float = 16.0
    dropout_rate_per_byte: float = 0.0
    dropout_mean_bytes: float = 256.0
    slip_rate_per_byte: float = 0.0


def _span_mask(
    size: int, rate: float, mean_length: float, rng: np.random.Generator
) -> np.ndarray:
    """Marks bytes covered by events that start at `rate` and have geometric lengths."""
    mask = np.zeros(size, dtype=bool)
    if rate <= 0.0 or size == 0:
        return mask
    starts = np.flatnonzero(rng.random(size) < rate)
    lengths = rng.geometric(1.0 / mean_length, starts.size)
    for start, length in zip(starts.tolist(), lengths.tolist(), strict=True):
        mask[start : start + length] = True
    return mask


def impair(data: bytes, config: LineConfig, rng: np.random.Generator) -> bytes:
    """Returns `data` as received over a line with the configured faults."""
    received = np.frombuffer(data, dtype=np.uint8).copy()
    size = received.size

    if config.bit_error_rate > 0.0 and size > 0:
        flips = rng.binomial(8 * size, config.bit_error_rate)
        positions = rng.integers(0, 8 * size, flips)
        np.bitwise_xor.at(
            received, positions // 8, np.left_shift(1, positions % 8).astype(np.uint8)
        )

    burst = _span_mask(size, config.burst_rate_per_byte, config.burst_mean_bytes, rng)
    if burst.any():
        received[burst] = rng.integers(0, 256, int(burst.sum()), dtype=np.uint8)

    keep = ~_span_mask(size, config.dropout_rate_per_byte, config.dropout_mean_bytes, rng)

    if config.slip_rate_per_byte > 0.0 and size > 0:
        slips = np.flatnonzero(rng.random(size) < config.slip_rate_per_byte)
        deletions = slips[rng.random(slips.size) < 0.5]
        insertions = np.setdiff1d(slips, deletions)
        keep[deletions] = False
        inserted = rng.integers(0, 256, insertions.size, dtype=np.uint8)
        received = np.insert(received, insertions, inserted)
        keep = np.insert(keep, insertions, True)

    return bytes(received[keep].tobytes())
