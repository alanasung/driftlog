#pragma once

#include <cstddef>
#include <cstdint>

#include "hal.hpp"
#include "ratiometric.hpp"
#include "telemetry.hpp"

namespace driftlog {

struct ScanConfig {
    uint8_t sensor_count = 2;
    uint8_t reference_input = 2;   // ADC input wired across the reference resistor.
    uint8_t settle_discards = 1;   // Conversions dropped after each mux or polarity change.
    uint8_t oversample = 4;        // Conversions kept per input per polarity phase.
    int32_t adc_rail = 8388607;    // |code| at or above this is treated as saturated.
    int32_t min_reference_counts = 100000;  // Mean |code| below this means excitation loss.
};

constexpr size_t kPhasesPerScan = 4;

// Runs one complete scan per call and emits one telemetry frame.
//
// Each scan visits every input in a + - - + polarity sequence. The symmetric ordering
// cancels any offset that changes linearly in time, which plain + - alternation does not.
// If a humidity port is given, one humidity measurement follows the resistance conversions.
class ScanEngine {
public:
    ScanEngine(AdcPort& adc, ByteSink& sink, Clock& clock, const ScanConfig& config,
               uint16_t boot_id, HumidityPort* humidity = nullptr);

    // Returns false if the configuration cannot be encoded; nothing is emitted in that case.
    bool scan_once();

    uint32_t next_seq() const { return seq_; }

private:
    void sample_input(uint8_t input, Polarity polarity, ReversalAccumulator& accumulator);

    AdcPort& adc_;
    ByteSink& sink_;
    Clock& clock_;
    HumidityPort* humidity_;
    ScanConfig config_;
    uint16_t boot_id_;
    uint32_t seq_ = 0;
};

}  // namespace driftlog
