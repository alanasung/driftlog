// Hardware seams of the firmware core. A target supplies these interfaces; nothing else in
// firmware/core knows what board it runs on. HumidityPort is optional.
#pragma once

#include <cstddef>
#include <cstdint>

namespace driftlog {

enum class Polarity : int8_t { Positive = 1, Negative = -1 };

class AdcPort {
public:
    virtual ~AdcPort() = default;
    // Blocks for one conversion of `input` with the excitation current set to `polarity`.
    virtual int32_t convert(uint8_t input, Polarity polarity) = 0;
};

class HumidityPort {
public:
    virtual ~HumidityPort() = default;
    // Triggers one measurement and fills the six response bytes. Returns false if the
    // sensor did not respond.
    virtual bool measure(uint8_t (&response)[6]) = 0;
};

class ByteSink {
public:
    virtual ~ByteSink() = default;
    virtual void write(const uint8_t* data, size_t length) = 0;
};

class Clock {
public:
    virtual ~Clock() = default;
    virtual uint64_t now_us() = 0;
};

}  // namespace driftlog
