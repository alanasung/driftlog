# driftlog

A data acquisition stack for long unattended cryogenic and environmental monitoring. It samples resistive temperature sensors and a digital humidity sensor, converts resistance with IEC 60751 or Lake Shore `.340` calibration curves, moves the data over an unreliable serial link with full loss accounting, shows it on a live local front panel, and watches for a temperature sensor slowly drifting away from a co-located reference.

Everything here runs in simulation. No part of it has touched real hardware.

## Problem

A thermometer that drifts by a few millikelvin per hour looks healthy on a live plot, and a fixed alarm band only trips once the error is already large. Over days of unattended running, the acquisition chain also has to survive line noise and dropouts, and say exactly what data it lost.

## Approach

| Part | Location | What it does |
|---|---|---|
| Firmware core | `firmware/core` | Portable C++17 with no Arduino dependency. Ratiometric sampling against a reference resistor, with excitation reversed in a + - - + sequence. Reads an SHT4x-type humidity sensor and checks the CRC-8 on each of its data words. Frames use COBS, CRC-16, sequence numbers and timestamps. |
| Targets | `firmware/targets` | `native` feeds the core simulated ADC codes. `esp32` is a thin ADS124S08 and SHT4x layer that has never been compiled for ESP32. |
| Host | `host/driftlog` | Stream decoder with byte-level accounting, Callendar-Van Dusen and Lake Shore curve calibrations, humidity and dew point conversion, drift detectors, SQLite logging, terminal readout. |
| Front panel | `host/driftlog/panel.py` | Local web panel served by the host: strip charts, current values, detector alarms, link health, logging switch. |
| Simulator | `host/driftlog/sim` | Sensor physics and line faults, driving the compiled firmware over a pipe or pty. Synthetic cryogenic sensor curves with exact inverses. |
| Evaluation | `eval` | Frame recovery, humidity fault flagging, calibration table error, throughput, detection delay and false alarms. |

**Why a CUSUM.** Slow drift is a small, persistent shift, and a CUSUM accumulates small shifts that no single sample reveals. It runs on 6-minute block means of the residual `T_sensor - T_reference`, which cancels room temperature changes common to both sensors. All three detectors are calibrated to the same 5 % per-run false-alarm target on separate drift-free runs, so that delays can be compared.

**What the residual still contains.** Two sensors with different time constants leave a residual of about `(tau_ref - tau_sensor) dT/dt`, which follows the daily cycle and every room temperature wander. The rest is slow real disturbance: a gradient with a 3 h correlation time and airflow-modulated self-heating. Both make consecutive block means strongly correlated, which a CUSUM does not expect. The block detectors therefore:

1. learn, per run during the first 12 h, an offset and a lag coefficient by regressing block means on the reference temperature's rate of change between consecutive blocks, and subtract both afterwards;
2. (CUSUM only) subtract a fixed AR(1) prediction from each block deviation and accumulate the standardized prediction error. The AR(1) coefficient and the scales come from separate drift-free runs.

**Lake Shore curves.** `host/driftlog/lakeshore.py` reads and writes the `.340` layout (header plus up to 200 breakpoints) for the resistive formats: 3 (ohm against kelvin) and 4 (log10 ohm against kelvin). It interpolates linearly in the curve's own sensor units, as Lake Shore documents for its instruments (Model 346 manual, section 4.1), so a format 4 curve is linear in log10 R between breakpoints. It enforces the documented ordering (sensor units increasing with point number, Model 336 manual, section 5.9.1) and returns NaN outside the curve instead of extrapolating. Callendar-Van Dusen is defined only down to 73.15 K, so below that a calibration curve is the only option.

The synthetic sensors in `host/driftlog/sim/cryosensor.py` are not Lake Shore calibrations. The NTC one has the form ln(R / R_inf) = (T0 / T)^0.5, giving about 60 ohm at 300 K and 6 kohm at 4 K, roughly the span of a Cernox-type sensor but not its shape: it is much flatter near room temperature than a real one.

**Front panel.** `make panel` replays a simulated 48 h run through the firmware, with 5 mK/h drift injected at 24 h, and serves a page at http://127.0.0.1:8765/. An acquisition thread feeds the decoder, detectors and optional SQLite log under one lock; the page polls `/api/state?since=N` every 500 ms for new points and draws them on canvases. It uses only the Python standard library and has no external scripts or styles. `--device PATH` reads a serial device instead.

![Front panel during a simulated run, 32.8 h in, after both detectors alarmed on drift injected at 24 h](docs/panel.png)

**Four-wire sensing and current reversal.** The measurement model assumes four-wire sensing, so lead resistance does not appear. The firmware's fixed 1 mA excitation suits a Pt100 but not a high-resistance NTC sensor: it would dissipate about 6 mW in 6 kohm. At microamp currents the warm end of an NTC curve gives very little signal: for the synthetic sensor at 300 K and 10 uA it is 0.60 mV, and an uncancelled 2 uV thermal EMF would read as 3.3 K (computed, not measured). That is the case the + - - + reversal exists for. Switchable excitation is not implemented.

**Simulated physics.** Parameters were fixed before any detector results were examined:

| Effect | Model |
|---|---|
| Room temperature | 22 degC, 1.5 K daily cycle, 0.2 K Ornstein-Uhlenbeck (OU) wander with 2 h correlation |
| Gradient between sensors | 2 mK OU with 3 h correlation, plus a 1 mK daily component |
| Sensor response | First-order lag, 60 to 120 s per sensor |
| Self-heating | 1 mA excitation, 2.5 mW/K dissipation with 10 % spread, 3 % airflow modulation |
| Sensor tolerance | R0 within 0.06 ohm of 100 ohm |
| Excitation and reference | 20 ppm/K current, 50 ppm OU wander, 200 ohm reference at 5 ppm/K |
| ADC | 24-bit, 312.5 mV full scale, 0.6 uV noise per conversion, 2 uV thermal EMF, settling error after each switch |
| Humidity | Dew point 8 degC with 0.8 K OU wander over 6 h; relative humidity from the room temperature by the Magnus formula. Sensor offsets up to 1.8 %RH and 0.2 K per run, noise 0.08 %RH and 0.04 K, 16-bit ticks. A reply is lost with probability 1e-3 and has one bit flipped with probability 1e-3. Added after the drift study, and drawn after all other random values so it cannot change the temperature channels |

## How to run

Requires `clang++` or `g++`, `make` and `python3`. Python dependencies install into `.venv`.

```
make test   # firmware unit tests with sanitizers, ESP32 stub check, pytest, ruff, mypy
make demo   # live terminal readout of a simulated run with injected drift
make panel  # live front panel at http://127.0.0.1:8765/ for the same kind of run
make eval   # all studies; rewrites results/results.json and the tables below
```

GitHub Actions runs `make test` on `ubuntu-latest` and `macos-latest` for every push (`.github/workflows/test.yml`). `make eval` has only been run on macOS.

`make eval` runs about 2,850 simulated 72 h runs through the compiled firmware. It took 896 s for the committed results on a machine shared with other jobs (1- and 5-minute load averages of 31 and 42 on 10 CPUs when checked once during the run), against 491 s for the previous results; throughput fell by about half for the same reason. Throughput and timings vary between runs; the link, drift, humidity and calibration results are fixed by their seeds and were unchanged by the rerun.

To read a real serial device: `PYTHONPATH=host .venv/bin/python -m driftlog monitor --device PATH`. This path has only been tested against a pty.

## Results

<!-- results:begin -->
Generated by `make eval` on macOS-15.7.9-arm64-arm-64bit-Mach-O (10 CPUs) in 896 s.

### Frame recovery under line faults

10 runs of 20,000 frames per condition. "Predicted" is (1 - BER)^(8 (L + 1)) for a frame of L wire bytes, an independent check on the decoder.

| Line condition | Frames sent | Recovered | Predicted | Corrupt segments rejected | Corrupt frames accepted | Losses reported by gap accounting |
|---|---|---|---|---|---|---|
| clean | 200,000 | 100.000 % | n/a | 0 | 0 | n/a |
| ber_1e-6 | 200,000 | 99.966 % | 99.968 % | 69 | 0 | 100.00 % |
| ber_1e-5 | 200,000 | 99.681 % | 99.681 % | 633 | 0 | 100.00 % |
| ber_1e-4 | 200,000 | 96.872 % | 96.851 % | 6,341 | 0 | 100.00 % |
| ber_1e-3 | 200,000 | 72.596 % | 72.603 % | 55,765 | 1 | 99.98 % |
| ber_1e-2 | 200,000 | 4.247 % | 4.011 % | 199,664 | 1 | 99.79 % |
| bursts | 200,000 | 94.663 % | n/a | 7,991 | 0 | 99.99 % |
| dropouts | 200,000 | 96.812 % | n/a | 781 | 0 | 100.00 % |
| byte_slips | 200,000 | 96.146 % | n/a | 7,627 | 0 | 99.96 % |
| combined | 200,000 | 95.574 % | n/a | 7,959 | 0 | 99.98 % |

### Drift detector false alarms

All constants come from 150 drift-free 72 h runs and thresholds from 1000 more. Rates below are from separate test seeds.

- Lag compensation reduced the RMS block-mean deviation from 5.44 mK to 3.65 mK (median learned lag coefficient magnitude 18.4 s). The block threshold uses the compensated scale.
- The CUSUM's AR(1) coefficient is 0.741 and its innovation scale 2.46 mK. After prewhitening, its input has autocorrelation -0.364 at lag 1 and 0.095 at lag 10 (1 h).
- The same CUSUM fed independent N(0, 1) input would need h = 8.1 (5 %) and 9.6 (1 %). In a drift-free run, the longest same-sided excursion of the CUSUM input beyond k has a median length of 0.5 h.

The last column is the chance of seeing at least the observed count of false alarms when the threshold is a correctly computed quantile of the calibration runs, which accounts for both the finite calibration set and the finite test set.

| Target per run | Detector | Calibrated threshold | False alarms | Rate (95 % CI) | P(at least this many if calibrated) |
|---|---|---|---|---|---|
| 0.05 | CUSUM | 25.31 | 40 / 1000 | 4.0 % (3.0 % to 5.4 %) | 0.86 |
| 0.05 | Fixed threshold on block means | 4.069 | 44 / 1000 | 4.4 % (3.3 % to 5.9 %) | 0.74 |
| 0.05 | Fixed threshold on raw samples (naive) | 0.03646 | 54 / 1000 | 5.4 % (4.2 % to 7.0 %) | 0.34 |
| 0.01 | CUSUM | 42.97 | 15 / 1000 | 1.5 % (0.9 % to 2.5 %) | 0.15 |
| 0.01 | Fixed threshold on block means | 4.573 | 8 / 1000 | 0.8 % (0.4 % to 1.6 %) | 0.69 |
| 0.01 | Fixed threshold on raw samples (naive) | 0.04366 | 9 / 1000 | 0.9 % (0.5 % to 1.7 %) | 0.59 |

### Drift detection

Each cell covers 100 runs at the 5 % per-run false-alarm calibration. Delay is measured from the true onset. A miss counts as infinite delay, so "not reached" means at most half of the runs alarmed after onset.

| Injected fault | CUSUM: detected, median delay | Block threshold: detected, median delay | Raw threshold: detected, median delay |
|---|---|---|---|
| ramp_1_mK_per_h | 99.0 %, 10.6 h | 98.0 %, 11.2 h | 97.0 %, 27.5 h |
| ramp_2_mK_per_h | 99.0 %, 6.8 h | 98.0 %, 6.3 h | 97.0 %, 14.3 h |
| ramp_5_mK_per_h | 100.0 %, 3.9 h | 100.0 %, 2.9 h | 98.0 %, 6.1 h |
| ramp_10_mK_per_h | 100.0 %, 2.5 h | 98.0 %, 1.6 h | 99.0 %, 3.3 h |
| ramp_20_mK_per_h | 99.0 %, 1.5 h | 97.0 %, 0.8 h | 96.0 %, 1.6 h |
| step_20_mK | 99.0 %, 1.3 h | 99.0 %, 0.1 h | 42.0 %, not reached |
| common_mode_10_mK_per_h | 3.0 %, not reached | 3.0 %, not reached | 0.0 %, not reached |

### Humidity channel

20 runs of 24 h through the firmware, with replies lost at a rate of 0.001 and one bit flipped at 0.001 per read. Offsets and scatter are against the simulated air, so they only confirm that the chain reproduces the assumed sensor model.

| Quantity | Value |
|---|---|
| Reads | 172,800 |
| No reply (injected / flagged) | 175 / 175 |
| Single bit flipped (injected / flagged by CRC-8) | 179 / 179 |
| Damaged reads passed as good | 0 |
| Good reads flagged | 0 |
| Largest per-run RH offset from truth | 1.69 %RH |
| Median RH scatter about that offset | 0.080 %RH |
| Median air temperature scatter | 40.0 mK |
| Relative humidity seen | 32.2 to 56.1 %RH |

### Calibration tables

Synthetic sensors only, no genuine Lake Shore curve. Each table is interpolated linearly in its sensor units, as Lake Shore instruments do, and compared with the closed-form curve it was sampled from at 20,001 temperatures. Tables are rounded to the instrument setting resolution (0.00001 log10 ohm, 0.001 ohm, six significant digits in kelvin) unless marked unrounded. Rounding narrows each table slightly, so up to 2 grid points at its ends read as out of range.

Synthetic NTC sensor, ln(R / 33 ohm) = (108 K / T)^0.5, breakpoints evenly spaced in log T. Largest error:

| Breakpoints (units) | 4 to 20 K | 20 to 100 K | 100 to 325 K | Relative |
|---|---|---|---|---|
| 25 (log10 ohm) | 119.7 mK | 623.9 mK | 1,873.4 mK | 0.633 % |
| 50 (log10 ohm) | 29.1 mK | 144.0 mK | 474.4 mK | 0.154 % |
| 100 (log10 ohm) | 7.0 mK | 38.2 mK | 119.9 mK | 0.039 % |
| 200 (log10 ohm) | 1.8 mK | 9.7 mK | 32.9 mK | 0.011 % |
| 100 (log10 ohm, unrounded) | 7.2 mK | 36.8 mK | 117.6 mK | 0.037 % |
| 100 (ohm) | 12.8 mK | 49.5 mK | 136.7 mK | 0.100 % |

Pt100 by Callendar-Van Dusen, 75 to 325 K, breakpoints evenly spaced in T:

| Breakpoints (units) | Largest error |
|---|---|
| 25 (ohm) | 10.9 mK |
| 50 (ohm) | 3.1 mK |
| 100 (ohm) | 1.8 mK |
| 200 (ohm) | 1.6 mK |
| 200 (ohm, unrounded) | 0.2 mK |

### Throughput

| Path | Median frames/s | Slowest run frames/s | Median MB/s |
|---|---|---|---|
| Firmware to decoder, pipe | 54,141 | 51,737 | 2.11 |
| Firmware to decoder, pty | 45,827 | 45,701 | 1.79 |
| Full pipeline with SQLite, pipe | 29,917 | 29,893 | 1.17 |

Each frame is 39 bytes on the wire. Computed, not measured: a 115200 baud UART carries at most 295 frames/s, and a scan of 60 conversions takes 3.0 s on a 20 samples/s ADC.

### Superseded designs

**Second design** (`results/results_v2_pooled_scale.json`). The CUSUM ran directly on block means standardized by a scale pooled over 150 drift-free runs (5.28 mK), with no lag compensation and no prewhitening, and calibrated to h = 207.6. Thresholds came from 300 calibration runs.

| Target per run | Detector | Calibrated threshold | False alarms | Rate (95 % CI) | P(at least this many if calibrated) |
|---|---|---|---|---|---|
| 0.05 | CUSUM | 207.6 | 32 / 400 | 8.0 % (5.7 % to 11.1 %) | 0.05 |
| 0.05 | Fixed threshold on block means | 5.271 | 13 / 400 | 3.2 % (1.9 % to 5.5 %) | 0.88 |
| 0.05 | Fixed threshold on raw samples (naive) | 0.03602 | 20 / 400 | 5.0 % (3.3 % to 7.6 %) | 0.49 |
| 0.01 | CUSUM | 339.8 | 4 / 400 | 1.0 % (0.4 % to 2.5 %) | 0.49 |
| 0.01 | Fixed threshold on block means | 6.008 | 1 / 400 | 0.2 % (0.0 % to 1.4 %) | 0.92 |
| 0.01 | Fixed threshold on raw samples (naive) | 0.04263 | 1 / 400 | 0.2 % (0.0 % to 1.4 %) | 0.92 |

Results from 100 runs per fault:

| Injected fault | CUSUM: detected, median delay | Block threshold: detected, median delay | Raw threshold: detected, median delay |
|---|---|---|---|
| ramp_1_mK_per_h | 100.0 %, 17.1 h | 98.0 %, 23.1 h | 98.0 %, 28.5 h |
| ramp_2_mK_per_h | 100.0 %, 11.2 h | 99.0 %, 11.5 h | 97.0 %, 14.1 h |
| ramp_5_mK_per_h | 100.0 %, 7.1 h | 99.0 %, 5.1 h | 97.0 %, 6.2 h |
| ramp_10_mK_per_h | 100.0 %, 5.0 h | 94.0 %, 2.9 h | 95.0 %, 3.2 h |
| ramp_20_mK_per_h | 100.0 %, 3.5 h | 98.0 %, 1.5 h | 97.0 %, 1.7 h |
| step_20_mK | 100.0 %, 6.2 h | 80.0 %, 5.0 h | 46.0 %, not reached |
| common_mode_10_mK_per_h | 7.0 %, not reached | 3.0 %, not reached | 1.0 %, not reached |

**First design** (`results/results_v1_per_run_scale.json`). The detector estimated its noise scale separately in each run's 12 h training window and calibrated to h = 119.9. Results from 300 runs per fault:

| Injected fault | CUSUM: detected, median delay | Block threshold: detected, median delay | Raw threshold: detected, median delay |
|---|---|---|---|
| ramp_1_mK_per_h | 98.0 %, 18.6 h | 83.0 %, 23.2 h | 98.3 %, 27.3 h |
| ramp_2_mK_per_h | 99.0 %, 12.5 h | 97.3 %, 12.2 h | 97.3 %, 14.5 h |
| ramp_5_mK_per_h | 100.0 %, 7.3 h | 98.3 %, 5.4 h | 97.0 %, 6.1 h |
| ramp_10_mK_per_h | 99.3 %, 4.8 h | 96.7 %, 2.7 h | 98.3 %, 3.1 h |
| ramp_20_mK_per_h | 100.0 %, 3.4 h | 98.7 %, 1.5 h | 98.0 %, 1.6 h |
| step_20_mK | 98.3 %, 6.5 h | 62.0 %, 8.4 h | 40.3 %, not reached |
| common_mode_10_mK_per_h | 4.0 %, not reached | 2.3 %, not reached | 3.3 %, not reached |
<!-- results:end -->

### Reading the results

- **Why h was 207.6, and what fixed it.** In the second design the CUSUM accumulated block means whose correlation lasted many hours. On drift-free calibration runs, regressing on the reference temperature's rate of change removed (5.44^2 - 3.65^2) / 5.44^2 = 55 % of the block-mean variance, so the lag mismatch between sensors was the largest single cause. The rest is slow gradient and self-heating noise. With lag compensation and AR(1) prewhitening, h fell to 25.3. That is still three times the 8.1 an independent input would need, so the CUSUM's assumptions still hold only roughly. The AR(1) model over-corrects at lag 1 (autocorrelation -0.36) while some slow memory remains at lag 10 (0.09).
- **Why the false-alarm rate was 8.0 %.** The calibration and test paths were checked to be identical, so this was not a mismatch. A threshold taken as the 95th percentile of 300 calibration runs has its own sampling error, which the Wilson interval on the test runs ignores. Including it, a correctly calibrated detector shows 32 or more alarms in 400 test runs with probability 0.05: unlucky, not a bug. The revision uses 1000 calibration and 1000 test runs. The CUSUM then measured 4.0 % (95 % CI 3.0 % to 5.4 %) against its 5 % target, and 1.5 % (0.9 % to 2.5 %) against the 1 % target, which a correct calibration exceeds with probability 0.15.
- **The CUSUM is now faster, but it is no longer the best detector.** Lag compensation helps the block threshold even more. The CUSUM is fastest only on the slowest ramp (10.6 h at 1 mK/h, against 11.2 h and 27.5 h). From 2 mK/h upwards the lag-compensated block threshold alarms sooner, for example 0.8 h against 1.5 h at 20 mK/h, and it catches a 20 mK step within 0.1 h against 1.3 h. The main gain of this revision came from removing a known physical term, not from the choice of detector. Against the second design, CUSUM delays fell from 17.1 h to 10.6 h at 1 mK/h and from 3.5 h to 1.5 h at 20 mK/h.
- **The naive raw threshold is unchanged** (27.5 h at 1 mK/h, 42 of 100 steps caught), because it does not see the reference temperature.
- **Common-mode drift is invisible by construction.** When both sensors drift together, alarm rates stay at about the false-alarm level. A reference comparison also cannot say which of the two sensors moved.
- **CRC-16 is not absolute.** With the 39-byte frames that carry humidity, the final run accepted 1 corrupt frame out of 55,765 rejected segments at a bit error rate of 1e-3, and 1 out of 199,664 at 1e-2. The 34-byte frames of the earlier runs accepted none in the second run and 1 in about 581,000 in the first. These rates are of the order 2^-16 suggests for heavily corrupted frames. A line that bad would need CRC-32.
- **Humidity faults were all caught.** All 175 lost replies and all 179 single-bit flips in 172,800 reads were flagged, and no good read was flagged. A CRC-8 detects every single-bit error, so this checks the wiring of the path rather than the strength of the check.

## Limitations

- **No hardware.** The ESP32 target was never cross-compiled, flashed or run. `make test` only type-checks it against hand-written stub headers, and its ADS124S08 register values are unverified.
- **Simulated sensors only.** The detector results depend on the disturbance model above, and the thresholds would need recalibrating on a real installation. The simulator and the host share the same Callendar-Van Dusen equation, so calibration model error is not tested.
- **No cryogenic validation.** The `.340` parser and interpolation have only been run on files this repository generates from synthetic curves, never on a genuine Lake Shore curve. No cryogenic sensor goes through the firmware, whose fixed 1 mA excitation and 312.5 mV range would not suit one. The calibration table study measures interpolation against a made-up curve, not against a real sensor.
- **Front panel.** Viewed only in headless Chrome on macOS. It binds to localhost and has no authentication. The `--device` path has not been run against anything, not even a pty. It replays simulated time faster than real time, so it has not been left running for days.
- **Humidity is checked only against its own model.** The sensor figures are typical datasheet values taken on trust, and the simulator and host share the tick and Magnus formulas. The SHT4x address, command and timing in the ESP32 layer are unverified. The detector does not use humidity, and humidity drift is not monitored.
- **Two detector revisions.** Both earlier designs are shown above. The test seeds were replaced at each revision, but the simulator and the detectors were designed by the same author who evaluated them, and the lag regressor was chosen after studying the simulator's drift-free residual.
- **The lag model is first order.** It assumes each sensor is a single time constant. A sensor with two thermal paths, or a lag that changes with airflow, would leave a residual the regression does not remove.
- **Gap accounting cannot see the ends of a run.** Frames lost before the first valid frame or after the last one are not counted, which is why reported losses fall slightly short of 100 %.
- **Throughput is a software limit on one laptop.** It says nothing about real UART or ADC timing.
