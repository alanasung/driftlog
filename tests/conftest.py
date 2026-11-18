from __future__ import annotations

import pytest

from driftlog.sim.harness import FIRMWARE_BINARY


@pytest.fixture(scope="session", autouse=True)
def require_firmware_binary() -> None:
    if not FIRMWARE_BINARY.exists():
        pytest.fail(f"{FIRMWARE_BINARY} is missing; run `make build` first", pytrace=False)
