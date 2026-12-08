"""Lake Shore curve files (.340) and breakpoint interpolation.

A Lake Shore curve is a header plus up to 200 breakpoints, each a value in sensor units and a
temperature in kelvin. Resistive sensors use data format 3 (ohm against kelvin, usual for
platinum) or format 4 (log10 ohm against kelvin, usual for NTC sensors such as Cernox).

Interpolation follows the documented instrument behaviour:

* Lake Shore Model 346 manual, section 4.1 "Curve Setup and Usage", subsection "Curve
  Breakpoints": the instrument "uses linear interpolation to calculate the temperature between
  breakpoints". The interpolation is linear in the curve's own sensor units, so for format 4 it
  is linear in log10(R) against T, not in R and not in log T.
* Lake Shore Model 336 manual, section 5.9.1 "Edit Curve": breakpoints are entered with the
  sensor units value increasing as the point number increases.

One deliberate difference: the Model 346 extrapolates from the last two breakpoints a little
beyond the curve. This module returns NaN outside the breakpoint range instead, so an
out-of-range reading is never logged as a temperature.

Only resistive formats are accepted. The parser was written from the documented layout and has
only been run against files this repository generates; no genuine Lake Shore file is included.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path

FORMAT_OHM_PER_K = 3
FORMAT_LOG_OHM_PER_K = 4
COEFFICIENT_NEGATIVE = 1
COEFFICIENT_POSITIVE = 2
MAX_BREAKPOINTS = 200

_FORMAT_NAMES = {FORMAT_OHM_PER_K: "Ohms/Kelvin", FORMAT_LOG_OHM_PER_K: "Log Ohms/Kelvin"}
_COEFFICIENT_NAMES = {COEFFICIENT_NEGATIVE: "Negative", COEFFICIENT_POSITIVE: "Positive"}
# Setting resolution of each format (Model 346 manual, table 4.1), used when writing a file.
_UNITS_DECIMALS = {FORMAT_OHM_PER_K: 3, FORMAT_LOG_OHM_PER_K: 5}


class CurveFormatError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Curve340:
    sensor_model: str
    serial_number: str
    data_format: int
    setpoint_limit_k: float
    temperature_coefficient: int
    units: tuple[float, ...]
    kelvin: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.data_format not in _FORMAT_NAMES:
            raise CurveFormatError(
                f"data format {self.data_format} is not a resistive format (3 or 4)"
            )
        if self.temperature_coefficient not in _COEFFICIENT_NAMES:
            raise CurveFormatError(
                f"unknown temperature coefficient {self.temperature_coefficient}"
            )
        if len(self.units) != len(self.kelvin):
            raise CurveFormatError("units and temperatures differ in length")
        if not 2 <= len(self.units) <= MAX_BREAKPOINTS:
            raise CurveFormatError(f"a curve needs 2 to {MAX_BREAKPOINTS} breakpoints")
        if any(b <= a for a, b in zip(self.units, self.units[1:], strict=False)):
            raise CurveFormatError("sensor units must increase strictly with point number")
        if any(t <= 0.0 for t in self.kelvin):
            raise CurveFormatError("temperatures must be positive")
        if self.data_format == FORMAT_OHM_PER_K and self.units[0] <= 0.0:
            raise CurveFormatError("resistances must be positive")
        steps = [b - a for a, b in zip(self.kelvin, self.kelvin[1:], strict=False)]
        rising = self.temperature_coefficient == COEFFICIENT_POSITIVE
        if not all((s > 0.0) if rising else (s < 0.0) for s in steps):
            raise CurveFormatError(
                "temperature is not strictly monotonic in the direction of the stated coefficient"
            )

    def _units_of(self, resistance_ohm: float) -> float:
        if self.data_format == FORMAT_LOG_OHM_PER_K:
            return math.log10(resistance_ohm) if resistance_ohm > 0.0 else math.nan
        return resistance_ohm

    def to_kelvin(self, resistance_ohm: float) -> float:
        """T = T0 + (S - S0) (T1 - T0) / (S1 - S0) between the bracketing breakpoints.

        Returns NaN outside the breakpoint range.
        """
        s = self._units_of(resistance_ohm)
        if math.isnan(s) or not self.units[0] <= s <= self.units[-1]:
            return math.nan
        upper = min(bisect.bisect_right(self.units, s), len(self.units) - 1)
        lower = upper - 1
        s0, s1 = self.units[lower], self.units[upper]
        t0, t1 = self.kelvin[lower], self.kelvin[upper]
        return t0 + (s - s0) * (t1 - t0) / (s1 - s0)

    def to_ohm(self, kelvin: float) -> float:
        """Exact inverse of `to_kelvin` on the same piecewise-linear curve."""
        ascending = self.temperature_coefficient == COEFFICIENT_POSITIVE
        temperatures = self.kelvin if ascending else self.kelvin[::-1]
        units = self.units if ascending else self.units[::-1]
        if not temperatures[0] <= kelvin <= temperatures[-1]:
            return math.nan
        upper = min(bisect.bisect_right(temperatures, kelvin), len(temperatures) - 1)
        lower = upper - 1
        t0, t1 = temperatures[lower], temperatures[upper]
        s = units[lower] + (kelvin - t0) * (units[upper] - units[lower]) / (t1 - t0)
        return 10.0**s if self.data_format == FORMAT_LOG_OHM_PER_K else s


def _header_value(line: str) -> tuple[str, str]:
    key, _, value = line.partition(":")
    # Drop a trailing parenthesised comment such as "(Log Ohms/Kelvin)".
    return key.strip().lower(), value.split("(", 1)[0].strip()


def parse_340(text: str) -> Curve340:
    header: dict[str, str] = {}
    numbers: list[int] = []
    units: list[float] = []
    kelvin: list[float] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) == 3 and fields[0].isdigit():
            if not header:
                raise CurveFormatError("breakpoint before header")
            numbers.append(int(fields[0]))
            units.append(float(fields[1]))
            kelvin.append(float(fields[2]))
        elif ":" in line and not numbers:
            key, value = _header_value(line)
            header[key] = value
        elif not line.lower().startswith("no."):
            raise CurveFormatError(f"unrecognised line: {raw!r}")

    try:
        data_format = int(header["data format"].split()[0])
        coefficient = int(header["temperature coefficient"].split()[0])
        setpoint_limit = float(header["setpoint limit"].split()[0])
    except (KeyError, IndexError, ValueError) as error:
        raise CurveFormatError(f"missing or malformed header field: {error}") from error
    if numbers != list(range(1, len(numbers) + 1)):
        raise CurveFormatError("breakpoints must be numbered 1, 2, 3, ... without gaps")
    declared = header.get("number of breakpoints")
    if declared is not None and int(declared.split()[0]) != len(numbers):
        raise CurveFormatError(f"header declares {declared} breakpoints, file has {len(numbers)}")
    return Curve340(
        sensor_model=header.get("sensor model", ""),
        serial_number=header.get("serial number", ""),
        data_format=data_format,
        setpoint_limit_k=setpoint_limit,
        temperature_coefficient=coefficient,
        units=tuple(units),
        kelvin=tuple(kelvin),
    )


def read_340(path: Path) -> Curve340:
    return parse_340(path.read_text())


def format_340(curve: Curve340) -> str:
    """Writes units at the format's setting resolution and temperatures to six significant
    digits."""
    decimals = _UNITS_DECIMALS[curve.data_format]
    lines = [
        f"Sensor Model:   {curve.sensor_model}",
        f"Serial Number:  {curve.serial_number}",
        f"Data Format:    {curve.data_format}      ({_FORMAT_NAMES[curve.data_format]})",
        f"SetPoint Limit: {curve.setpoint_limit_k:.3f}      (Kelvin)",
        f"Temperature coefficient:  {curve.temperature_coefficient} "
        f"({_COEFFICIENT_NAMES[curve.temperature_coefficient]})",
        f"Number of Breakpoints:   {len(curve.units)}",
        "",
        "No.   Units      Temperature (K)",
        "",
    ]
    lines += [
        f"{number:3d}  {u:.{decimals}f}  {t:.6g}"
        for number, (u, t) in enumerate(zip(curve.units, curve.kelvin, strict=True), start=1)
    ]
    return "\n".join(lines) + "\n"


def quantize(curve: Curve340) -> Curve340:
    """The curve as an instrument would hold it: units at the format's resolution, six
    significant digits in temperature."""
    return parse_340(format_340(curve))
