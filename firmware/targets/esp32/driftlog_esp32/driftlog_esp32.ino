// ESP32 target: an ADS124S08 24-bit ADC over SPI, an H-bridge that reverses the excitation
// current, and an SHT4x humidity sensor over I2C. UNTESTED: never compiled by an ESP32
// toolchain or run on hardware. Register values, the SHT4x address and command, and its
// measurement time must be checked against the datasheets during bring-up.
#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>

#include "scan_engine.hpp"

namespace {

constexpr uint8_t kPinChipSelect = 5;
constexpr uint8_t kPinDataReady = 4;
constexpr uint8_t kPinExcitationReverse = 16;
constexpr uint32_t kScanPeriodUs = 10000000;

constexpr uint8_t kCmdStart = 0x08;
constexpr uint8_t kCmdReadData = 0x12;
constexpr uint8_t kCmdWriteRegister = 0x40;
constexpr uint8_t kRegInputMux = 0x02;
constexpr uint8_t kRegPga = 0x03;
constexpr uint8_t kRegReference = 0x05;
constexpr uint8_t kPgaEnabledGain8 = 0x0B;
constexpr uint8_t kInternalReferenceOn = 0x3A;

// Differential input pairs, as (positive << 4) | negative.
constexpr uint8_t kInputMux[] = {0x01, 0x23, 0x45};

class Ads124s08 final : public driftlog::AdcPort {
public:
    void begin() {
        pinMode(kPinChipSelect, OUTPUT);
        pinMode(kPinDataReady, INPUT);
        pinMode(kPinExcitationReverse, OUTPUT);
        digitalWrite(kPinChipSelect, HIGH);
        SPI.begin();
        write_register(kRegPga, kPgaEnabledGain8);
        write_register(kRegReference, kInternalReferenceOn);
    }

    int32_t convert(uint8_t input, driftlog::Polarity polarity) override {
        digitalWrite(kPinExcitationReverse,
                     polarity == driftlog::Polarity::Negative ? HIGH : LOW);
        write_register(kRegInputMux, kInputMux[input]);
        command(kCmdStart);
        while (digitalRead(kPinDataReady) == HIGH) {
            delayMicroseconds(50);
        }
        return read_code();
    }

private:
    void select() {
        SPI.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE1));
        digitalWrite(kPinChipSelect, LOW);
    }

    void deselect() {
        digitalWrite(kPinChipSelect, HIGH);
        SPI.endTransaction();
    }

    void command(uint8_t value) {
        select();
        SPI.transfer(value);
        deselect();
    }

    void write_register(uint8_t reg, uint8_t value) {
        select();
        SPI.transfer(static_cast<uint8_t>(kCmdWriteRegister | reg));
        SPI.transfer(0);
        SPI.transfer(value);
        deselect();
    }

    int32_t read_code() {
        select();
        SPI.transfer(kCmdReadData);
        uint32_t raw = 0;
        for (int i = 0; i < 3; ++i) {
            raw = (raw << 8) | SPI.transfer(0);
        }
        deselect();
        // Sign-extend the 24-bit two's complement result.
        return static_cast<int32_t>(raw << 8) / 256;
    }
};

constexpr uint8_t kSht4xAddress = 0x44;
constexpr uint8_t kSht4xMeasureHighRepeatability = 0xFD;
constexpr unsigned long kSht4xMeasureMs = 10;

class Sht4x final : public driftlog::HumidityPort {
public:
    void begin() { Wire.begin(); }

    bool measure(uint8_t (&response)[6]) override {
        Wire.beginTransmission(kSht4xAddress);
        Wire.write(kSht4xMeasureHighRepeatability);
        if (Wire.endTransmission() != 0) {
            return false;
        }
        delay(kSht4xMeasureMs);
        if (Wire.requestFrom(kSht4xAddress, static_cast<uint8_t>(sizeof response)) !=
            sizeof response) {
            return false;
        }
        for (uint8_t& byte : response) {
            byte = static_cast<uint8_t>(Wire.read());
        }
        return true;
    }
};

class SerialSink final : public driftlog::ByteSink {
public:
    void write(const uint8_t* data, size_t length) override { Serial.write(data, length); }
};

class MonotonicClock final : public driftlog::Clock {
public:
    uint64_t now_us() override { return static_cast<uint64_t>(esp_timer_get_time()); }
};

Ads124s08 adc;
Sht4x humidity;
SerialSink sink;
MonotonicClock monotonic_clock;
driftlog::ScanEngine* engine = nullptr;
uint64_t next_scan_us = 0;

}  // namespace

void setup() {
    Serial.begin(115200);
    adc.begin();
    humidity.begin();
    static driftlog::ScanEngine scan_engine(adc, sink, monotonic_clock, driftlog::ScanConfig{},
                                            static_cast<uint16_t>(esp_random() & 0xFFFFU),
                                            &humidity);
    engine = &scan_engine;
}

void loop() {
    const uint64_t now = monotonic_clock.now_us();
    if (now >= next_scan_us) {
        next_scan_us = now + kScanPeriodUs;
        engine->scan_once();
    }
    delay(1);
}
