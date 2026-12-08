"""Runs the compiled firmware core as a subprocess, over a pipe or a raw pty."""

from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import tty
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from driftlog.sim.physics import ScanLayout

REPO_ROOT = Path(__file__).resolve().parents[3]
FIRMWARE_BINARY = REPO_ROOT / "build" / "driftlog_sim"

Transport = Literal["pipe", "pty"]

_CHUNK_BYTES = 1 << 16
_PTY_DRAIN_TIMEOUT_S = 0.2


@dataclass(frozen=True, slots=True)
class FirmwareDescription:
    sensor_count: int
    reference_input: int
    settle_discards: int
    oversample: int
    phases: int
    adc_rail: int
    min_reference_counts: int
    humidity: bool

    def layout(self) -> ScanLayout:
        return ScanLayout(
            phases=self.phases,
            inputs=self.sensor_count + 1,
            settle_discards=self.settle_discards,
            oversample=self.oversample,
            humidity=self.humidity,
        )


@lru_cache(maxsize=1)
def describe_firmware() -> FirmwareDescription:
    """Reads the scan configuration from the binary so the simulator cannot disagree with it."""
    output = subprocess.run(
        [str(FIRMWARE_BINARY), "--describe"], check=True, capture_output=True, text=True
    ).stdout
    return FirmwareDescription(**json.loads(output))


def _feed_stimulus(process: subprocess.Popen[bytes], stimulus: bytes) -> None:
    assert process.stdin is not None
    try:
        process.stdin.write(stimulus)
        process.stdin.close()
    except BrokenPipeError:
        pass  # The firmware exited early; its return code reports why.


def stream_firmware(
    stimulus: bytes, transport: Transport = "pipe", boot_id: int = 1
) -> Generator[bytes]:
    """Yields telemetry bytes as the firmware produces them."""
    command = [str(FIRMWARE_BINARY), "--boot-id", str(boot_id)]
    if transport == "pipe":
        chunks = _stream_over_pipe(command, stimulus)
    else:
        chunks = _stream_over_pty(command, stimulus)
    yield from chunks


def _stream_over_pipe(command: list[str], stimulus: bytes) -> Iterator[bytes]:
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert process.stdout is not None
    feeder = threading.Thread(target=_feed_stimulus, args=(process, stimulus), daemon=True)
    feeder.start()
    drained = False
    try:
        while chunk := os.read(process.stdout.fileno(), _CHUNK_BYTES):
            yield chunk
        drained = True
    finally:
        _shut_down(process, feeder, drained)
        process.stdout.close()


def _stream_over_pty(command: list[str], stimulus: bytes) -> Iterator[bytes]:
    master, slave = os.openpty()
    # Raw mode stops the line discipline from rewriting bytes such as 0x0A.
    tty.setraw(slave)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=slave)
    feeder = threading.Thread(target=_feed_stimulus, args=(process, stimulus), daemon=True)
    feeder.start()
    drained = False
    try:
        # The slave stays open here until the output is drained: closing it can discard
        # bytes still queued in the pty on macOS.
        while not drained:
            readable, _, _ = select.select([master], [], [], _PTY_DRAIN_TIMEOUT_S)
            if readable:
                chunk = os.read(master, _CHUNK_BYTES)
                if chunk:
                    yield chunk
                else:
                    drained = True
            elif process.poll() is not None:
                drained = True
    finally:
        _shut_down(process, feeder, drained)
        os.close(slave)
        os.close(master)


def _shut_down(
    process: subprocess.Popen[bytes], feeder: threading.Thread, drained: bool
) -> None:
    """Reaps the firmware. A consumer that stops reading early leaves it blocked, so kill it."""
    if not drained:
        process.kill()
    return_code = process.wait()
    feeder.join()
    if drained and return_code != 0:
        raise RuntimeError(f"firmware exited with status {return_code}")


def run_firmware(stimulus: bytes, transport: Transport = "pipe", boot_id: int = 1) -> bytes:
    return b"".join(stream_firmware(stimulus, transport, boot_id))
