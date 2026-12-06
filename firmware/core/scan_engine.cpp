#include "scan_engine.hpp"

namespace driftlog {
namespace {

constexpr Polarity kPhaseOrder[kPhasesPerScan] = {Polarity::Positive, Polarity::Negative,
                                                  Polarity::Negative, Polarity::Positive};

}  // namespace

ScanEngine::ScanEngine(AdcPort& adc, ByteSink& sink, Clock& clock, const ScanConfig& config,
                       uint16_t boot_id, HumidityPort* humidity)
    : adc_(adc),
      sink_(sink),
      clock_(clock),
      humidity_(humidity),
      config_(config),
      boot_id_(boot_id) {}

void ScanEngine::sample_input(uint8_t input, Polarity polarity,
                              ReversalAccumulator& accumulator) {
    for (uint8_t i = 0; i < config_.settle_discards; ++i) {
        (void)adc_.convert(input, polarity);
    }
    for (uint8_t i = 0; i < config_.oversample; ++i) {
        accumulator.add(adc_.convert(input, polarity), polarity, config_.adc_rail);
    }
}

bool ScanEngine::scan_once() {
    if (config_.sensor_count > kMaxChannels || config_.oversample == 0) {
        return false;
    }

    TelemetryFrame frame;
    frame.boot_id = boot_id_;
    frame.seq = seq_;
    frame.t_us = clock_.now_us();
    frame.channel_count = config_.sensor_count;

    ReversalAccumulator sensors[kMaxChannels];
    ReversalAccumulator reference;
    for (Polarity polarity : kPhaseOrder) {
        for (uint8_t input = 0; input < config_.sensor_count; ++input) {
            sample_input(input, polarity, sensors[input]);
        }
        sample_input(config_.reference_input, polarity, reference);
    }

    const auto conversions = static_cast<int64_t>(reference.count());
    const int64_t min_reference_sum = config_.min_reference_counts * conversions;
    for (uint8_t input = 0; input < config_.sensor_count; ++input) {
        frame.channels[input] = compute_ratio(sensors[input], reference, min_reference_sum);
    }
    frame.ref_mean_counts = static_cast<int32_t>(reference.signed_sum() / conversions);
    frame.humidity = read_humidity(humidity_);

    uint8_t wire[kMaxWireBytes];
    const size_t length = encode_frame(frame, wire, sizeof wire);
    if (length == 0) {
        return false;
    }
    sink_.write(wire, length);
    ++seq_;
    return true;
}

}  // namespace driftlog
