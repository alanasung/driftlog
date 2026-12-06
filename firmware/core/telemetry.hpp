// Wire format, little-endian:
//   version:u8 boot_id:u16 seq:u32 t_us:u64 ref_mean_counts:i32 channel_count:u8
//   { ratio_q24:i32 status:u8 } * channel_count
//   humidity_status:u8 humidity_t_ticks:u16 humidity_rh_ticks:u16
//   crc16:u16 over everything above
// The whole block is COBS-encoded and terminated with a single 0x00.
#pragma once

#include <cstddef>
#include <cstdint>

#include "cobs.hpp"
#include "humidity.hpp"

namespace driftlog {

constexpr uint8_t kTelemetryVersion = 2;
constexpr size_t kMaxChannels = 4;
constexpr size_t kHeaderBytes = 20;
constexpr size_t kChannelBytes = 5;
constexpr size_t kHumidityBytes = 5;
constexpr size_t kCrcBytes = 2;
constexpr size_t kMaxPayloadBytes =
    kHeaderBytes + kChannelBytes * kMaxChannels + kHumidityBytes + kCrcBytes;
constexpr size_t kMaxWireBytes = cobs_max_encoded(kMaxPayloadBytes) + 1;

enum ChannelStatus : uint8_t {
    kStatusOk = 0,
    kStatusSaturated = 1U << 0,
    kStatusReferenceLow = 1U << 1,
    kStatusRatioOverflow = 1U << 2,
};

struct ChannelReading {
    int32_t ratio_q24 = 0;
    uint8_t status = kStatusOk;
};

struct TelemetryFrame {
    uint16_t boot_id = 0;
    uint32_t seq = 0;
    uint64_t t_us = 0;
    int32_t ref_mean_counts = 0;
    uint8_t channel_count = 0;
    ChannelReading channels[kMaxChannels];
    HumidityReading humidity;
};

// Returns the number of bytes written including the delimiter, or 0 if the frame is
// malformed or `capacity` is below kMaxWireBytes.
size_t encode_frame(const TelemetryFrame& frame, uint8_t* output, size_t capacity);

}  // namespace driftlog
