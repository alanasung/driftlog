// Digital relative humidity sensor of the Sensirion SHT4x type.
//
// One measurement returns six bytes: temperature MSB, LSB, CRC-8, humidity MSB, LSB, CRC-8.
// The core checks both CRCs and forwards the raw 16-bit ticks; the host converts them, so the
// conversion constants live in one place and the raw reading is what gets logged.
#pragma once

#include <cstddef>
#include <cstdint>

#include "hal.hpp"

namespace driftlog {

constexpr size_t kHumidityResponseBytes = 6;

enum HumidityStatus : uint8_t {
    kHumidityOk = 0,
    kHumidityAbsent = 1U << 0,     // No humidity sensor is configured on this target.
    kHumidityNoResponse = 1U << 1, // The sensor did not acknowledge or return data.
    kHumidityCrcError = 1U << 2,   // A word failed its CRC-8; both ticks are zeroed.
};

struct HumidityReading {
    uint8_t status = kHumidityAbsent;
    uint16_t temperature_ticks = 0;
    uint16_t humidity_ticks = 0;
};

// CRC-8 with polynomial 0x31 and initial value 0xFF, as used on every Sensirion data word.
uint8_t sensirion_crc8(const uint8_t* data, size_t length);

// Takes one measurement. A null port reports kHumidityAbsent.
HumidityReading read_humidity(HumidityPort* port);

}  // namespace driftlog
