#include "telemetry.hpp"

#include "crc16.hpp"

namespace driftlog {
namespace {

class LittleEndianWriter {
public:
    explicit LittleEndianWriter(uint8_t* buffer) : buffer_(buffer) {}

    void u8(uint8_t value) { buffer_[size_++] = value; }

    void u16(uint16_t value) { put(value, 2); }
    void u32(uint32_t value) { put(value, 4); }
    void u64(uint64_t value) { put(value, 8); }
    void i32(int32_t value) { u32(static_cast<uint32_t>(value)); }

    size_t size() const { return size_; }

private:
    void put(uint64_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) {
            buffer_[size_++] = static_cast<uint8_t>((value >> (8 * i)) & 0xFFU);
        }
    }

    uint8_t* buffer_;
    size_t size_ = 0;
};

}  // namespace

size_t encode_frame(const TelemetryFrame& frame, uint8_t* output, size_t capacity) {
    if (frame.channel_count > kMaxChannels || capacity < kMaxWireBytes) {
        return 0;
    }

    uint8_t payload[kMaxPayloadBytes];
    LittleEndianWriter writer(payload);
    writer.u8(kTelemetryVersion);
    writer.u16(frame.boot_id);
    writer.u32(frame.seq);
    writer.u64(frame.t_us);
    writer.i32(frame.ref_mean_counts);
    writer.u8(frame.channel_count);
    for (size_t i = 0; i < frame.channel_count; ++i) {
        writer.i32(frame.channels[i].ratio_q24);
        writer.u8(frame.channels[i].status);
    }
    writer.u8(frame.humidity.status);
    writer.u16(frame.humidity.temperature_ticks);
    writer.u16(frame.humidity.humidity_ticks);
    writer.u16(crc16_ccitt(payload, writer.size()));

    const size_t encoded = cobs_encode(payload, writer.size(), output, capacity - 1);
    if (encoded == 0) {
        return 0;
    }
    output[encoded] = 0;
    return encoded + 1;
}

}  // namespace driftlog
