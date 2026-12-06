// Unit tests for the portable firmware core. Exits non-zero on the first failed check.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cobs.hpp"
#include "crc16.hpp"
#include "humidity.hpp"
#include "ratiometric.hpp"
#include "scan_engine.hpp"
#include "telemetry.hpp"

using namespace driftlog;

namespace {

int checks_run = 0;

#define CHECK(condition)                                                         \
    do {                                                                         \
        ++checks_run;                                                            \
        if (!(condition)) {                                                      \
            std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (false)

std::vector<uint8_t> cobs_decode(const std::vector<uint8_t>& encoded) {
    std::vector<uint8_t> out;
    size_t i = 0;
    while (i < encoded.size()) {
        const uint8_t code = encoded[i++];
        CHECK(code != 0);
        for (uint8_t j = 1; j < code; ++j) {
            CHECK(i < encoded.size());
            out.push_back(encoded[i++]);
        }
        if (code != 0xFF && i < encoded.size()) {
            out.push_back(0);
        }
    }
    return out;
}

std::vector<uint8_t> encode(const std::vector<uint8_t>& input) {
    std::vector<uint8_t> out(cobs_max_encoded(input.size()));
    const size_t n = cobs_encode(input.data(), input.size(), out.data(), out.size());
    out.resize(n);
    return out;
}

void test_crc_check_value() {
    const char* text = "123456789";
    CHECK(crc16_ccitt(reinterpret_cast<const uint8_t*>(text), 9) == 0x29B1);
    CHECK(crc16_ccitt(nullptr, 0) == 0xFFFF);
}

void test_cobs_published_vectors() {
    CHECK(encode({}) == std::vector<uint8_t>({0x01}));
    CHECK(encode({0x00}) == std::vector<uint8_t>({0x01, 0x01}));
    CHECK(encode({0x00, 0x00}) == std::vector<uint8_t>({0x01, 0x01, 0x01}));
    CHECK(encode({0x11, 0x22, 0x00, 0x33}) ==
          std::vector<uint8_t>({0x03, 0x11, 0x22, 0x02, 0x33}));
    CHECK(encode({0x11, 0x00, 0x00, 0x00}) ==
          std::vector<uint8_t>({0x02, 0x11, 0x01, 0x01, 0x01}));
}

void test_cobs_block_boundaries() {
    for (size_t length : {253U, 254U, 255U, 508U, 509U}) {
        std::vector<uint8_t> input(length);
        for (size_t i = 0; i < length; ++i) {
            input[i] = static_cast<uint8_t>(i % 255 + 1);
        }
        const std::vector<uint8_t> encoded = encode(input);
        CHECK(encoded.size() <= cobs_max_encoded(length));
        for (uint8_t byte : encoded) {
            CHECK(byte != 0);
        }
        CHECK(cobs_decode(encoded) == input);
    }
}

void test_cobs_roundtrip_pseudorandom() {
    unsigned state = 12345;
    for (int trial = 0; trial < 2000; ++trial) {
        state = state * 1103515245U + 12345U;
        std::vector<uint8_t> input((state >> 16) % 600);
        for (uint8_t& byte : input) {
            state = state * 1103515245U + 12345U;
            // Skew towards zero so that runs of zeros are exercised.
            byte = (state >> 16) % 4 == 0 ? 0 : static_cast<uint8_t>(state >> 20);
        }
        const std::vector<uint8_t> encoded = encode(input);
        for (uint8_t byte : encoded) {
            CHECK(byte != 0);
        }
        CHECK(cobs_decode(encoded) == input);
    }
}

void test_cobs_rejects_small_buffer() {
    const uint8_t input[4] = {1, 2, 3, 4};
    uint8_t output[4];
    CHECK(cobs_encode(input, sizeof input, output, sizeof output) == 0);
}

void test_frame_layout_and_crc() {
    TelemetryFrame frame;
    frame.boot_id = 0x1234;
    frame.seq = 0xDEADBEEF;
    frame.t_us = 0x0102030405060708ULL;
    frame.ref_mean_counts = -2;
    frame.channel_count = 2;
    frame.channels[0] = {0x01000000, kStatusOk};
    frame.channels[1] = {-1, kStatusSaturated};
    frame.humidity = {kHumidityOk, 0x6666, 0x8001};

    uint8_t wire[kMaxWireBytes];
    const size_t length = encode_frame(frame, wire, sizeof wire);
    CHECK(length > 0);
    CHECK(wire[length - 1] == 0);
    for (size_t i = 0; i + 1 < length; ++i) {
        CHECK(wire[i] != 0);
    }

    const std::vector<uint8_t> decoded =
        cobs_decode(std::vector<uint8_t>(wire, wire + length - 1));
    CHECK(decoded.size() == kHeaderBytes + 2 * kChannelBytes + kHumidityBytes + kCrcBytes);
    CHECK(decoded[0] == kTelemetryVersion);
    CHECK(decoded[1] == 0x34 && decoded[2] == 0x12);
    CHECK(decoded[3] == 0xEF && decoded[6] == 0xDE);
    CHECK(decoded[7] == 0x08 && decoded[14] == 0x01);
    CHECK(decoded[19] == 2);
    const size_t humidity = kHeaderBytes + 2 * kChannelBytes;
    CHECK(decoded[humidity] == kHumidityOk);
    CHECK(decoded[humidity + 1] == 0x66 && decoded[humidity + 2] == 0x66);
    CHECK(decoded[humidity + 3] == 0x01 && decoded[humidity + 4] == 0x80);
    const size_t body = decoded.size() - kCrcBytes;
    const uint16_t crc = crc16_ccitt(decoded.data(), body);
    CHECK(decoded[body] == (crc & 0xFF) && decoded[body + 1] == (crc >> 8));
}

void test_frame_rejects_bad_arguments() {
    TelemetryFrame frame;
    uint8_t wire[kMaxWireBytes];
    frame.channel_count = kMaxChannels + 1;
    CHECK(encode_frame(frame, wire, sizeof wire) == 0);
    frame.channel_count = 1;
    CHECK(encode_frame(frame, wire, kMaxWireBytes - 1) == 0);
}

void test_sensirion_crc_datasheet_vector() {
    const uint8_t word[] = {0xBE, 0xEF};
    CHECK(sensirion_crc8(word, sizeof word) == 0x92);
}

// Humidity sensor that replays one fixed response.
class FakeHumidity final : public HumidityPort {
public:
    uint8_t response[6] = {0x66, 0x66, 0x00, 0x80, 0x01, 0x00};
    bool responds = true;
    int measurements = 0;

    FakeHumidity() {
        response[2] = sensirion_crc8(response, 2);
        response[5] = sensirion_crc8(response + 3, 2);
    }

    bool measure(uint8_t (&out)[6]) override {
        ++measurements;
        std::memcpy(out, response, sizeof out);
        return responds;
    }
};

void test_humidity_reading_checks_both_words() {
    FakeHumidity sensor;
    HumidityReading reading = read_humidity(&sensor);
    CHECK(reading.status == kHumidityOk);
    CHECK(reading.temperature_ticks == 0x6666);
    CHECK(reading.humidity_ticks == 0x8001);

    for (size_t byte : {size_t{0}, size_t{2}, size_t{4}, size_t{5}}) {
        FakeHumidity corrupted;
        corrupted.response[byte] ^= 0x10;
        reading = read_humidity(&corrupted);
        CHECK(reading.status == kHumidityCrcError);
        CHECK(reading.temperature_ticks == 0 && reading.humidity_ticks == 0);
    }

    sensor.responds = false;
    CHECK(read_humidity(&sensor).status == kHumidityNoResponse);
    CHECK(read_humidity(nullptr).status == kHumidityAbsent);
}

// ADC model that can apply an offset drifting linearly with conversion count.
class FakeAdc final : public AdcPort {
public:
    double sensor_volts[2] = {100.0, 110.0};
    double reference_volts = 200.0;
    double counts_per_volt = 10000.0;
    double offset_counts = 0.0;
    double offset_slope_per_conversion = 0.0;
    double settle_error_counts = 0.0;
    int32_t forced_code = 0;
    bool force = false;
    std::vector<int> polarity_log;
    int conversions = 0;

    int32_t convert(uint8_t input, Polarity polarity) override {
        const double volts = input == 2 ? reference_volts : sensor_volts[input];
        const int sign = polarity == Polarity::Positive ? 1 : -1;
        const bool changed = input != last_input_ || sign != last_sign_;
        last_input_ = input;
        last_sign_ = sign;
        polarity_log.push_back(sign);
        const double offset = offset_counts + offset_slope_per_conversion * conversions;
        ++conversions;
        if (force) {
            return forced_code;
        }
        const double settle = changed ? settle_error_counts : 0.0;
        return static_cast<int32_t>(
            std::lround(sign * volts * counts_per_volt + offset + settle));
    }

private:
    int last_input_ = -1;
    int last_sign_ = 0;
};

class CaptureSink final : public ByteSink {
public:
    std::vector<uint8_t> bytes;
    void write(const uint8_t* data, size_t length) override {
        bytes.insert(bytes.end(), data, data + length);
    }
};

class FixedClock final : public Clock {
public:
    uint64_t now_us() override { return 42; }
};

struct DecodedFrame {
    uint32_t seq;
    int32_t ratio[2];
    uint8_t status[2];
    uint8_t humidity_status;
    uint16_t humidity_ticks;
};

int32_t read_i32(const std::vector<uint8_t>& bytes, size_t offset) {
    uint32_t value = 0;
    for (size_t i = 0; i < 4; ++i) {
        value |= static_cast<uint32_t>(bytes[offset + i]) << (8 * i);
    }
    return static_cast<int32_t>(value);
}

DecodedFrame scan_and_decode(FakeAdc& adc, const ScanConfig& config = ScanConfig{},
                             HumidityPort* humidity = nullptr) {
    CaptureSink sink;
    FixedClock clock;
    ScanEngine engine(adc, sink, clock, config, 7, humidity);
    CHECK(engine.scan_once());
    CHECK(!sink.bytes.empty() && sink.bytes.back() == 0);
    sink.bytes.pop_back();
    const std::vector<uint8_t> payload = cobs_decode(sink.bytes);
    DecodedFrame frame{};
    frame.seq = static_cast<uint32_t>(read_i32(payload, 3));
    frame.ratio[0] = read_i32(payload, kHeaderBytes);
    frame.status[0] = payload[kHeaderBytes + 4];
    frame.ratio[1] = read_i32(payload, kHeaderBytes + kChannelBytes);
    frame.status[1] = payload[kHeaderBytes + kChannelBytes + 4];
    const size_t humidity_offset = kHeaderBytes + 2 * kChannelBytes;
    frame.humidity_status = payload[humidity_offset];
    frame.humidity_ticks =
        static_cast<uint16_t>(payload[humidity_offset + 3] | (payload[humidity_offset + 4] << 8));
    return frame;
}

double ratio_value(int32_t q24) {
    return static_cast<double>(q24) / 16777216.0;
}

void test_ratio_recovers_resistance_ratio() {
    FakeAdc adc;
    const DecodedFrame frame = scan_and_decode(adc);
    CHECK(frame.status[0] == kStatusOk && frame.status[1] == kStatusOk);
    CHECK(std::fabs(ratio_value(frame.ratio[0]) - 0.5) < 1e-6);
    CHECK(std::fabs(ratio_value(frame.ratio[1]) - 0.55) < 1e-6);
}

void test_ratio_ignores_excitation_scale() {
    FakeAdc nominal;
    FakeAdc scaled;
    scaled.counts_per_volt = nominal.counts_per_volt * 1.25;
    const double a = ratio_value(scan_and_decode(nominal).ratio[0]);
    const double b = ratio_value(scan_and_decode(scaled).ratio[0]);
    CHECK(std::fabs(a - b) < 1e-6);
}

void test_reversal_cancels_constant_offset() {
    FakeAdc adc;
    adc.offset_counts = 5000.0;
    CHECK(std::fabs(ratio_value(scan_and_decode(adc).ratio[0]) - 0.5) < 1e-6);
}

void test_abba_cancels_linear_offset_drift() {
    FakeAdc adc;
    adc.offset_slope_per_conversion = 50.0;
    CHECK(std::fabs(ratio_value(scan_and_decode(adc).ratio[0]) - 0.5) < 1e-5);
}

void test_settling_conversions_are_discarded() {
    FakeAdc adc;
    adc.settle_error_counts = 100000.0;
    CHECK(std::fabs(ratio_value(scan_and_decode(adc).ratio[0]) - 0.5) < 1e-6);
}

void test_polarity_sequence_is_abba_for_every_input() {
    FakeAdc adc;
    ScanConfig config;
    (void)scan_and_decode(adc, config);
    const size_t per_phase = 3U * (config.settle_discards + config.oversample);
    CHECK(adc.polarity_log.size() == 4 * per_phase);
    CHECK(adc.polarity_log[0] == 1);
    CHECK(adc.polarity_log[per_phase] == -1);
    CHECK(adc.polarity_log[2 * per_phase] == -1);
    CHECK(adc.polarity_log[3 * per_phase] == 1);
}

void test_saturation_is_flagged() {
    FakeAdc adc;
    adc.force = true;
    adc.forced_code = ScanConfig{}.adc_rail;
    const DecodedFrame frame = scan_and_decode(adc);
    CHECK((frame.status[0] & kStatusSaturated) != 0);
    CHECK(frame.ratio[0] == 0);
}

void test_excitation_loss_is_flagged() {
    FakeAdc adc;
    adc.reference_volts = 0.001;
    const DecodedFrame frame = scan_and_decode(adc);
    CHECK((frame.status[0] & kStatusReferenceLow) != 0);
    CHECK(frame.ratio[1] == 0);
}

void test_ratio_overflow_is_flagged() {
    ReversalAccumulator sensor;
    ReversalAccumulator reference;
    sensor.add(8000000, Polarity::Positive, 8388607);
    reference.add(1000, Polarity::Positive, 8388607);
    const ChannelReading reading = compute_ratio(sensor, reference, 1);
    CHECK((reading.status & kStatusRatioOverflow) != 0);
    CHECK(reading.ratio_q24 == 0);
}

void test_negative_ratio_rounds_symmetrically() {
    ReversalAccumulator sensor;
    ReversalAccumulator reference;
    sensor.add(-1, Polarity::Positive, 8388607);
    reference.add(3, Polarity::Positive, 8388607);
    const int32_t negative = compute_ratio(sensor, reference, 1).ratio_q24;
    sensor.reset();
    sensor.add(1, Polarity::Positive, 8388607);
    CHECK(compute_ratio(sensor, reference, 1).ratio_q24 == -negative);
}

void test_scan_reports_humidity_once_per_frame() {
    FakeAdc adc;
    FakeHumidity humidity;
    const DecodedFrame frame = scan_and_decode(adc, ScanConfig{}, &humidity);
    CHECK(humidity.measurements == 1);
    CHECK(frame.humidity_status == kHumidityOk);
    CHECK(frame.humidity_ticks == 0x8001);

    FakeAdc plain_adc;
    CHECK(scan_and_decode(plain_adc).humidity_status == kHumidityAbsent);
}

void test_sequence_increments_per_scan() {
    FakeAdc adc;
    CaptureSink sink;
    FixedClock clock;
    ScanEngine engine(adc, sink, clock, ScanConfig{}, 7);
    CHECK(engine.next_seq() == 0);
    CHECK(engine.scan_once());
    CHECK(engine.scan_once());
    CHECK(engine.next_seq() == 2);
}

}  // namespace

int main() {
    test_crc_check_value();
    test_cobs_published_vectors();
    test_cobs_block_boundaries();
    test_cobs_roundtrip_pseudorandom();
    test_cobs_rejects_small_buffer();
    test_frame_layout_and_crc();
    test_frame_rejects_bad_arguments();
    test_sensirion_crc_datasheet_vector();
    test_humidity_reading_checks_both_words();
    test_ratio_recovers_resistance_ratio();
    test_ratio_ignores_excitation_scale();
    test_reversal_cancels_constant_offset();
    test_abba_cancels_linear_offset_drift();
    test_settling_conversions_are_discarded();
    test_polarity_sequence_is_abba_for_every_input();
    test_saturation_is_flagged();
    test_excitation_loss_is_flagged();
    test_ratio_overflow_is_flagged();
    test_negative_ratio_rounds_symmetrically();
    test_scan_reports_humidity_once_per_frame();
    test_sequence_increments_per_scan();
    std::printf("firmware core: %d checks passed\n", checks_run);
    return 0;
}
