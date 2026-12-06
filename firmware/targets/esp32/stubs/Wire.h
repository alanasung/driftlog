// Declarations only; see Arduino.h in this directory.
#pragma once

#include <cstddef>
#include <cstdint>

class TwoWire {
public:
    bool begin();
    void beginTransmission(uint8_t address);
    size_t write(uint8_t value);
    uint8_t endTransmission();
    uint8_t requestFrom(uint8_t address, uint8_t quantity);
    int read();
};
extern TwoWire Wire;
