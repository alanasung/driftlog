#pragma once

#include <cstddef>
#include <cstdint>

namespace driftlog {

// CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no final xor.
uint16_t crc16_ccitt(const uint8_t* data, size_t length);

}  // namespace driftlog
