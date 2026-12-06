#include "humidity.hpp"

namespace driftlog {

uint8_t sensirion_crc8(const uint8_t* data, size_t length) {
    uint8_t crc = 0xFF;
    for (size_t i = 0; i < length; ++i) {
        unsigned value = crc ^ data[i];
        for (int bit = 0; bit < 8; ++bit) {
            value = (value & 0x80U) != 0 ? (value << 1U) ^ 0x31U : value << 1U;
        }
        crc = static_cast<uint8_t>(value & 0xFFU);
    }
    return crc;
}

HumidityReading read_humidity(HumidityPort* port) {
    HumidityReading reading;
    if (port == nullptr) {
        return reading;
    }
    uint8_t response[kHumidityResponseBytes] = {};
    if (!port->measure(response)) {
        reading.status = kHumidityNoResponse;
        return reading;
    }
    if (sensirion_crc8(response, 2) != response[2] ||
        sensirion_crc8(response + 3, 2) != response[5]) {
        reading.status = kHumidityCrcError;
        return reading;
    }
    reading.status = kHumidityOk;
    reading.temperature_ticks = static_cast<uint16_t>((response[0] << 8) | response[1]);
    reading.humidity_ticks = static_cast<uint16_t>((response[3] << 8) | response[4]);
    return reading;
}

}  // namespace driftlog
