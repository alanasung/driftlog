#include "crc16.hpp"

#include <array>

namespace driftlog {
namespace {

constexpr std::array<uint16_t, 256> make_table() {
    std::array<uint16_t, 256> table{};
    for (unsigned byte = 0; byte < 256; ++byte) {
        unsigned crc = byte << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000U) != 0 ? (crc << 1) ^ 0x1021U : crc << 1;
        }
        table[byte] = static_cast<uint16_t>(crc & 0xFFFFU);
    }
    return table;
}

constexpr std::array<uint16_t, 256> kTable = make_table();

}  // namespace

uint16_t crc16_ccitt(const uint8_t* data, size_t length) {
    unsigned crc = 0xFFFFU;
    for (size_t i = 0; i < length; ++i) {
        crc = ((crc << 8) & 0xFFFFU) ^ kTable[((crc >> 8) ^ data[i]) & 0xFFU];
    }
    return static_cast<uint16_t>(crc);
}

}  // namespace driftlog
