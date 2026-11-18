#pragma once

#include <cstddef>
#include <cstdint>

namespace driftlog {

// Worst-case encoded size, excluding the trailing delimiter.
constexpr size_t cobs_max_encoded(size_t length) {
    return length + length / 254 + 1;
}

// Writes the COBS encoding of `input` to `output`, without a delimiter.
// Returns the encoded length, or 0 if `capacity` is too small.
size_t cobs_encode(const uint8_t* input, size_t length, uint8_t* output, size_t capacity);

}  // namespace driftlog
