#include "cobs.hpp"

namespace driftlog {

size_t cobs_encode(const uint8_t* input, size_t length, uint8_t* output, size_t capacity) {
    if (capacity < cobs_max_encoded(length)) {
        return 0;
    }
    size_t code_index = 0;
    size_t write_index = 1;
    uint8_t code = 1;
    for (size_t i = 0; i < length; ++i) {
        if (input[i] == 0) {
            output[code_index] = code;
            code_index = write_index++;
            code = 1;
            continue;
        }
        output[write_index++] = input[i];
        ++code;
        // A full 254-byte block carries no implicit zero, so only open a new block
        // if more input follows; otherwise the encoding would end in a spurious 0x01.
        if (code == 0xFF && i + 1 < length) {
            output[code_index] = code;
            code_index = write_index++;
            code = 1;
        }
    }
    output[code_index] = code;
    return write_index;
}

}  // namespace driftlog
