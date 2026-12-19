// Interactive Windows-only microphone capture and inference check.
#include <pulsevad/pulsevad.hpp>

#include <wasapi/device.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stop_token>
#include <thread>

namespace {

class CaptureRing final {
public:
    static constexpr std::size_t capacity = 32'768;

    bool try_write(std::span<const float> samples) noexcept {
        const std::uint64_t write = write_index_.load(std::memory_order_relaxed);
        const std::uint64_t read = read_index_.load(std::memory_order_acquire);
        const std::uint64_t available = capacity - (write - read);
        if (samples.size() > available) {
            dropped_packets_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        for (std::size_t i = 0; i < samples.size(); ++i) {
            samples_[(write + i) % capacity] = samples[i];
        }
        write_index_.store(write + samples.size(), std::memory_order_release);
        return true;
    }

    std::size_t read(std::span<float> destination) noexcept {
        const std::uint64_t read = read_index_.load(std::memory_order_relaxed);
        const std::uint64_t write = write_index_.load(std::memory_order_acquire);
        const std::size_t count = std::min<std::size_t>(
            destination.size(), static_cast<std::size_t>(write - read));
        for (std::size_t i = 0; i < count; ++i) {
            destination[i] = samples_[(read + i) % capacity];
        }
        read_index_.store(read + count, std::memory_order_release);
        return count;
    }

    std::uint64_t dropped_packets() const noexcept {
        return dropped_packets_.load(std::memory_order_relaxed);
    }

    void discard_pending() noexcept {
        const std::uint64_t write = write_index_.load(std::memory_order_acquire);
        read_index_.store(write, std::memory_order_release);
    }

private:
    std::array<float, capacity> samples_{};
    std::atomic<std::uint64_t> write_index_{0};
    std::atomic<std::uint64_t> read_index_{0};
    std::atomic<std::uint64_t> dropped_packets_{0};
};

void process_audio(CaptureRing& ring, std::stop_token stop_token) {
    pulsevad::StreamingDetector detector;
    std::array<float, pulsevad::window_samples> samples{};
    std::size_t buffered = 0;
    std::uint64_t observed_drops = ring.dropped_packets();

    while (!stop_token.stop_requested()) {
        const std::uint64_t current_drops = ring.dropped_packets();
        if (current_drops != observed_drops) {
            ring.discard_pending();
            detector.reset();
            buffered = 0;
            observed_drops = current_drops;
            std::cerr << "Capture overrun: dropped " << current_drops
                      << " audio packet(s); VAD state reset.\n";
        }

        const std::size_t needed = samples.size() - buffered;
        const std::size_t count = ring.read(
            std::span<float>(samples).subspan(buffered, needed));
        if (count == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds{2});
            continue;
        }
        buffered += count;
        if (buffered < samples.size()) {
            continue;
        }

        const auto results = detector.push(samples);
        for (const pulsevad::WindowResult& result : results) {
            std::cout << "score=" << result.speech_probability
                      << " speech=" << (result.is_speech ? "yes" : "no")
                      << " samples=[" << result.start_sample << ','
                      << result.end_sample << ")\n";
        }
        buffered = 0;
    }
}

}  // namespace

int main() {
    try {
        wasapi::DeviceConfig config;
        config.deviceId = L"default";
        config.deviceType = wasapi::DeviceType::Capture;
        config.sampleRateHz = pulsevad::sample_rate_hz;
        config.channelCount = 1;
        config.format = wasapi::AudioFormat::Int16;
        config.shareMode = wasapi::ShareMode::Shared;
        config.bufferSizeMs = wasapi::toMs(wasapi::LatencyMode::Low);

        auto device = wasapi::Device::create(config);
        const wasapi::DeviceInfo microphone = device->deviceInfo();
        const wasapi::NegotiatedAudioFormat actual_format =
            device->negotiatedAudioFormat();
        if (actual_format.sampleRateHz != pulsevad::sample_rate_hz ||
            actual_format.channelCount != 1 ||
            actual_format.format != wasapi::AudioFormat::Int16 ||
            actual_format.needsConversion) {
            std::cerr << "Unsupported negotiated capture format: "
                      << actual_format.sampleRateHz << " Hz, "
                      << actual_format.channelCount << " channel(s), "
                      << wasapi::getFormatName(actual_format.format)
                      << ". This example requires a 16 kHz mono Int16 client stream.\n";
            return 1;
        }
        std::wcout << L"Microphone: " << microphone.name << L"\n"
                   << L"Requested capture: 16 kHz, mono, Int16 client stream (Float32 callback)\n";

        CaptureRing ring;
        std::exception_ptr processor_error;
        device->setCallback([&ring](float* buffer, std::uint32_t frames) noexcept {
            static_cast<void>(ring.try_write(
                std::span<const float>(buffer, static_cast<std::size_t>(frames))));
        });

        std::jthread processor([&ring, &processor_error](std::stop_token stop_token) {
            try {
                process_audio(ring, stop_token);
            } catch (...) {
                processor_error = std::current_exception();
            }
        });

        device->start();
        std::cout << "Listening. Speak into the selected microphone; press Enter to stop.\n";
        std::cin.get();

        device->stop();
        processor.request_stop();
        processor.join();
        if (processor_error) {
            std::rethrow_exception(processor_error);
        }
        std::cout << "Stopped. Dropped capture packets: "
                  << ring.dropped_packets() << '\n';
        return 0;
    } catch (const wasapi::WasapiException& exception) {
        std::cerr << "WASAPI error: " << exception.what()
                  << " (code " << static_cast<int>(exception.code()) << ")\n";
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
    } catch (...) {
        std::cerr << "Error: microphone processing failed with an unknown exception.\n";
    }
    return 1;
}
