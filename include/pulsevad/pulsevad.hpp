#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace pulsevad::detail {
struct ModelData;
}

namespace pulsevad {

inline constexpr int sample_rate_hz = 16'000;
inline constexpr std::size_t window_samples = 3'200;
inline constexpr std::chrono::milliseconds window_duration{200};

struct Config {
    float speech_threshold = 0.5F;
    std::chrono::milliseconds minimum_speech_duration{100};
    std::chrono::milliseconds minimum_silence_duration{200};
};

struct WindowResult {
    std::uint64_t start_sample;
    std::uint64_t end_sample;
    float speech_probability;
    bool is_speech;
};

class Detector final {
public:
    Detector();
    explicit Detector(const std::filesystem::path& model_file);

    [[nodiscard]] float probability(std::span<const float> mono_16khz_window) const;

private:
    std::shared_ptr<const detail::ModelData> model_;
};

class SpeechSegmenter final {
public:
    explicit SpeechSegmenter(Config config = {});

    [[nodiscard]] bool push(float speech_probability);
    void reset() noexcept;
    [[nodiscard]] bool is_speech() const noexcept;

private:
    Config config_;
    std::chrono::milliseconds active_duration_{0};
    std::chrono::milliseconds silence_duration_{0};
    bool is_speech_ = false;
};

class StreamingDetector final {
public:
    explicit StreamingDetector(Config config = {});
    explicit StreamingDetector(
        const std::filesystem::path& model_file, Config config = {});

    [[nodiscard]] std::vector<WindowResult> push(std::span<const float> mono_16khz_samples);
    void set_config(Config config);
    void reset() noexcept;
    [[nodiscard]] std::uint64_t samples_seen() const noexcept;
    [[nodiscard]] std::size_t buffered_samples() const noexcept;

private:
    Detector detector_;
    SpeechSegmenter segmenter_;
    std::array<float, window_samples> window_{};
    std::size_t buffered_samples_ = 0;
    std::uint64_t samples_seen_ = 0;
};

}  // namespace pulsevad
