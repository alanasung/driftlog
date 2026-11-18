// Declarations only; see Arduino.h in this directory.
#pragma once

#include <cstdint>

constexpr uint8_t MSBFIRST = 1;
constexpr uint8_t SPI_MODE1 = 1;

struct SPISettings {
    SPISettings(uint32_t clock, uint8_t bit_order, uint8_t data_mode);
};

class SPIClass {
public:
    void begin();
    void beginTransaction(SPISettings settings);
    void endTransaction();
    uint8_t transfer(uint8_t value);
};
extern SPIClass SPI;
