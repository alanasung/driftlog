#include "ratiometric.hpp"

namespace driftlog {
namespace {

constexpr int64_t kQ24One = int64_t{1} << 24;

int64_t divide_rounded(int64_t numerator, int64_t denominator) {
    const bool negative = (numerator < 0) != (denominator < 0);
    const uint64_t n = numerator < 0 ? 0U - static_cast<uint64_t>(numerator)
                                     : static_cast<uint64_t>(numerator);
    const uint64_t d = denominator < 0 ? 0U - static_cast<uint64_t>(denominator)
                                       : static_cast<uint64_t>(denominator);
    const auto magnitude = static_cast<int64_t>((n + d / 2) / d);
    return negative ? -magnitude : magnitude;
}

}  // namespace

void ReversalAccumulator::add(int32_t code, Polarity polarity, int32_t adc_rail) {
    if (code >= adc_rail || code <= -adc_rail) {
        saturated_ = true;
    }
    signed_sum_ += polarity == Polarity::Positive ? int64_t{code} : -int64_t{code};
    ++count_;
}

void ReversalAccumulator::reset() {
    signed_sum_ = 0;
    count_ = 0;
    saturated_ = false;
}

ChannelReading compute_ratio(const ReversalAccumulator& sensor,
                             const ReversalAccumulator& reference,
                             int64_t min_reference_sum) {
    ChannelReading reading;
    if (sensor.saturated() || reference.saturated()) {
        reading.status |= kStatusSaturated;
    }
    if (reference.signed_sum() < min_reference_sum) {
        reading.status |= kStatusReferenceLow;
    }
    if (reading.status != kStatusOk) {
        return reading;
    }

    // Sums are bounded by 2^23 counts * 2^8 conversions, so the shift cannot overflow.
    const int64_t ratio = divide_rounded(sensor.signed_sum() * kQ24One, reference.signed_sum());
    if (ratio > INT32_MAX || ratio < INT32_MIN) {
        reading.status |= kStatusRatioOverflow;
        return reading;
    }
    reading.ratio_q24 = static_cast<int32_t>(ratio);
    return reading;
}

}  // namespace driftlog
