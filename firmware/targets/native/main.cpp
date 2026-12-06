// Native target: runs the unmodified firmware core against a simulated ADC.
//
// stdin carries the stimulus, one record per scan: t_us:u64, then one i32 per conversion in
// exactly the order the scan engine requests them, then the humidity sensor's reply as
// responded:u8 and six raw response bytes. stdout carries the telemetry bytes.
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "scan_engine.hpp"

namespace {

using driftlog::AdcPort;
using driftlog::ByteSink;
using driftlog::Clock;
using driftlog::HumidityPort;
using driftlog::Polarity;
using driftlog::ScanConfig;
using driftlog::ScanEngine;

class StimulusReader {
public:
    // Returns false on a clean EOF before any byte of the item was read.
    bool read_exact(uint8_t* out, size_t length) {
        size_t copied = 0;
        while (copied < length) {
            if (pos_ == end_ && !refill()) {
                if (copied != 0) {
                    std::fprintf(stderr, "driftlog_sim: truncated stimulus\n");
                    std::exit(2);
                }
                return false;
            }
            const size_t available = end_ - pos_;
            const size_t wanted = length - copied;
            const size_t n = available < wanted ? available : wanted;
            std::memcpy(out + copied, buffer_ + pos_, n);
            pos_ += n;
            copied += n;
        }
        return true;
    }

private:
    bool refill() {
        for (;;) {
            const ssize_t n = ::read(STDIN_FILENO, buffer_, sizeof buffer_);
            if (n > 0) {
                pos_ = 0;
                end_ = static_cast<size_t>(n);
                return true;
            }
            if (n == 0) {
                return false;
            }
            if (errno != EINTR) {
                std::perror("driftlog_sim: read");
                std::exit(2);
            }
        }
    }

    uint8_t buffer_[1 << 16];
    size_t pos_ = 0;
    size_t end_ = 0;
};

uint64_t decode_le(const uint8_t* bytes, int count) {
    uint64_t value = 0;
    for (int i = 0; i < count; ++i) {
        value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    }
    return value;
}

class StimulusAdc final : public AdcPort {
public:
    explicit StimulusAdc(StimulusReader& reader) : reader_(reader) {}

    int32_t convert(uint8_t /*input*/, Polarity /*polarity*/) override {
        uint8_t bytes[4];
        if (!reader_.read_exact(bytes, sizeof bytes)) {
            std::fprintf(stderr, "driftlog_sim: stimulus ended inside a scan\n");
            std::exit(2);
        }
        return static_cast<int32_t>(static_cast<uint32_t>(decode_le(bytes, 4)));
    }

private:
    StimulusReader& reader_;
};

class StimulusHumidity final : public HumidityPort {
public:
    explicit StimulusHumidity(StimulusReader& reader) : reader_(reader) {}

    bool measure(uint8_t (&response)[6]) override {
        uint8_t record[7];
        if (!reader_.read_exact(record, sizeof record)) {
            std::fprintf(stderr, "driftlog_sim: stimulus ended inside a scan\n");
            std::exit(2);
        }
        std::memcpy(response, record + 1, sizeof response);
        return record[0] != 0;
    }

private:
    StimulusReader& reader_;
};

class StimulusClock final : public Clock {
public:
    uint64_t now_us() override { return now_us_; }
    void set(uint64_t t_us) { now_us_ = t_us; }

private:
    uint64_t now_us_ = 0;
};

class FileDescriptorSink final : public ByteSink {
public:
    void write(const uint8_t* data, size_t length) override {
        size_t written = 0;
        while (written < length) {
            const ssize_t n = ::write(STDOUT_FILENO, data + written, length - written);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                std::perror("driftlog_sim: write");
                std::exit(2);
            }
            written += static_cast<size_t>(n);
        }
    }
};

void print_config(const ScanConfig& config) {
    std::printf(
        "{\"sensor_count\":%u,\"reference_input\":%u,\"settle_discards\":%u,"
        "\"oversample\":%u,\"phases\":%zu,\"adc_rail\":%d,\"min_reference_counts\":%d,"
        "\"humidity\":true}\n",
        config.sensor_count, config.reference_input, config.settle_discards, config.oversample,
        driftlog::kPhasesPerScan, config.adc_rail, config.min_reference_counts);
}

}  // namespace

int main(int argc, char** argv) {
    const ScanConfig config;
    uint16_t boot_id = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--describe") == 0) {
            print_config(config);
            return 0;
        }
        if (std::strcmp(argv[i], "--boot-id") == 0 && i + 1 < argc) {
            boot_id = static_cast<uint16_t>(std::strtoul(argv[++i], nullptr, 10));
            continue;
        }
        std::fprintf(stderr, "usage: driftlog_sim [--describe] [--boot-id N]\n");
        return 64;
    }

    StimulusReader reader;
    StimulusAdc adc(reader);
    StimulusHumidity humidity(reader);
    StimulusClock clock;
    FileDescriptorSink sink;
    ScanEngine engine(adc, sink, clock, config, boot_id, &humidity);

    uint8_t time_bytes[8];
    while (reader.read_exact(time_bytes, sizeof time_bytes)) {
        clock.set(decode_le(time_bytes, 8));
        if (!engine.scan_once()) {
            std::fprintf(stderr, "driftlog_sim: scan failed\n");
            return 3;
        }
    }
    return 0;
}
