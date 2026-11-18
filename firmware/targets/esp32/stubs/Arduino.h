// Declarations only, covering what the ESP32 target calls. Used to type-check that layer
// on a machine with no ESP32 toolchain. Not a substitute for a real cross-compile.
#pragma once

#include <cstddef>
#include <cstdint>

constexpr uint8_t OUTPUT = 1;
constexpr uint8_t INPUT = 0;
constexpr uint8_t LOW = 0;
constexpr uint8_t HIGH = 1;

void pinMode(uint8_t pin, uint8_t mode);
void digitalWrite(uint8_t pin, uint8_t value);
int digitalRead(uint8_t pin);
void delayMicroseconds(unsigned int us);
void delay(unsigned long ms);
uint32_t esp_random();
int64_t esp_timer_get_time();

class HardwareSerial {
public:
    void begin(unsigned long baud);
    size_t write(const uint8_t* data, size_t length);
};
extern HardwareSerial Serial;
