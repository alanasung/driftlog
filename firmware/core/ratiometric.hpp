// Ratiometric resistance measurement with excitation reversal.
//
// The sensor and a precision reference resistor carry the same excitation current, so
// V_sensor / V_reference = R_sensor / R_reference regardless of the current's value.
// Subtracting the reversed-polarity reading removes thermoelectric and amplifier offsets,
// which do not change sign with the current.
#pragma once

#include <cstdint>

#include "hal.hpp"
#include "telemetry.hpp"

namespace driftlog {

// Accumulates polarity-corrected conversions for one ADC input over one scan.
class ReversalAccumulator {
public:
    void add(int32_t code, Polarity polarity, int32_t adc_rail);
    void reset();

    int64_t signed_sum() const { return signed_sum_; }
    uint32_t count() const { return count_; }
    bool saturated() const { return saturated_; }

private:
    int64_t signed_sum_ = 0;
    uint32_t count_ = 0;
    bool saturated_ = false;
};

// Computes sensor/reference as Q8.24, rounding to nearest. Failures are reported in
// `status` and yield a ratio of zero.
ChannelReading compute_ratio(const ReversalAccumulator& sensor,
                             const ReversalAccumulator& reference,
                             int64_t min_reference_sum);

}  // namespace driftlog
