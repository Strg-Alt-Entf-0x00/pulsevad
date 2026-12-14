#include <pulsevad/pulsevad.hpp>

#include "frontend.hpp"
#include "model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template <typename Exception, typename Function>
void check_throws(Function&& function, std::string_view message) {
    try {
        function();
        check(false, message);
    } catch (const Exception&) {
    } catch (...) {
        check(false, message);
    }
}

std::array<float, pulsevad::window_samples> sine(float frequency, float amplitude) {
    std::array<float, pulsevad::window_samples> samples{};
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const double phase = 2.0 * 3.14159265358979323846 *
            static_cast<double>(frequency) * static_cast<double>(i) /
            static_cast<double>(pulsevad::sample_rate_hz);
        samples[i] = static_cast<float>(static_cast<double>(amplitude) * std::sin(phase));
    }
    return samples;
}

std::array<float, pulsevad::window_samples> lcg_noise() {
    std::array<float, pulsevad::window_samples> samples{};
    std::uint32_t state = 12345;
    for (float& sample : samples) {
        state = state * 1664525U + 1013904223U;
        const float unit = static_cast<float>(state >> 8U) / 16777216.0F;
        sample = unit * 0.24F - 0.12F;
    }
    return samples;
}

void test_official_model_goldens() {
    const pulsevad::Detector detector;
    const std::array<float, pulsevad::window_samples> silence{};
    const auto sine_440 = sine(440.0F, 0.5F);
    const auto sine_1000 = sine(1000.0F, 0.25F);
    const auto noise = lcg_noise();

    struct Golden {
        std::string_view name;
        std::span<const float> samples;
        float expected_probability;
    };
    const std::array<Golden, 4> goldens{{
        {"silence", silence, 0.0075930669F},
        {"440 Hz sine", sine_440, 0.0076220073F},
        {"1 kHz sine", sine_1000, 0.0044007250F},
        {"LCG noise", noise, 0.0135719394F},
    }};

    for (const Golden& golden : goldens) {
        const float actual = detector.probability(golden.samples);
        const float difference = std::abs(actual - golden.expected_probability);
        std::cout << "  " << golden.name << ": " << actual
                  << " (reference " << golden.expected_probability
                  << ", error " << difference << ")\n";
        if (difference > 3.0e-5F) {
            std::cerr << "FAIL: " << golden.name << " probability " << actual
                      << " differs from official PyTorch golden "
                      << golden.expected_probability << '\n';
            ++failures;
        }
    }
}

void test_official_frontend_goldens() {
    const auto input = sine(440.0F, 0.5F);
    pulsevad::detail::Features features{};
    pulsevad::detail::extract_features(
        input.data(), features, *pulsevad::detail::embedded_model());

    struct FeatureGolden {
        std::size_t index;
        float expected;
    };
    const std::array<FeatureGolden, 8> goldens{{
        {0, 2.441949129F},
        {1, 0.4648492038F},
        {10, -0.625308156F},
        {20, 3.090229988F},
        {21, 2.419870377F},
        {661, -0.4316248596F},
        {682, -0.4285328686F},
        {1343, 0.7533757687F},
    }};
    float maximum_error = 0.0F;
    for (const FeatureGolden& golden : goldens) {
        const float actual = features[golden.index];
        const float error = std::abs(actual - golden.expected);
        maximum_error = std::max(maximum_error, error);
        check(error < 5.0e-5F,
              "Frontend feature matches official NumPy golden");
    }
    std::cout << "  maximum selected feature error: " << maximum_error << '\n';
}

void test_input_validation() {
    const pulsevad::Detector detector;
    std::array<float, pulsevad::window_samples - 1> short_window{};
    check_throws<std::invalid_argument>(
        [&] { static_cast<void>(detector.probability(short_window)); },
        "Detector rejects an incomplete window");

    auto invalid_window = sine(440.0F, 0.5F);
    invalid_window[123] = std::numeric_limits<float>::quiet_NaN();
    check_throws<std::invalid_argument>(
        [&] { static_cast<void>(detector.probability(invalid_window)); },
        "Detector rejects NaN audio");

    auto extreme_window = sine(440.0F, 0.5F);
    for (std::size_t i = 0; i < extreme_window.size(); ++i) {
        extreme_window[i] = i % 2 == 0
            ? std::numeric_limits<float>::max()
            : -std::numeric_limits<float>::max();
    }
    const float extreme_probability = detector.probability(extreme_window);
    check(std::isfinite(extreme_probability) &&
              extreme_probability >= 0.0F && extreme_probability <= 1.0F,
          "Finite high-magnitude PCM does not overflow frontend arithmetic");

    pulsevad::Config invalid_config;
    invalid_config.speech_threshold = 1.1F;
    check_throws<std::invalid_argument>(
        [&] { pulsevad::SpeechSegmenter segmenter(invalid_config); },
        "Segmenter rejects thresholds outside [0, 1]");

    pulsevad::Config negative_duration;
    negative_duration.minimum_speech_duration = std::chrono::milliseconds{-1};
    check_throws<std::invalid_argument>(
        [&] { pulsevad::StreamingDetector stream(negative_duration); },
        "Streaming detector rejects negative durations");
}

void test_segmenter_hysteresis() {
    pulsevad::Config config;
    config.speech_threshold = 0.6F;
    config.minimum_speech_duration = std::chrono::milliseconds{400};
    config.minimum_silence_duration = std::chrono::milliseconds{400};
    pulsevad::SpeechSegmenter segmenter(config);

    check(!segmenter.push(0.6F), "Speech starts only after minimum speech duration");
    check(segmenter.push(0.9F), "Speech activates on the second positive window");
    check(segmenter.push(0.1F), "Speech remains active during minimum silence duration");
    check(!segmenter.push(0.1F), "Speech deactivates after minimum silence duration");
    segmenter.reset();
    check(!segmenter.is_speech(), "Reset clears segmenter state");
    check_throws<std::invalid_argument>(
        [&] { static_cast<void>(segmenter.push(std::numeric_limits<float>::infinity())); },
        "Segmenter rejects non-finite probabilities");
}

void test_streaming_boundaries_and_reset() {
    const pulsevad::Detector detector;
    pulsevad::StreamingDetector stream;
    const auto first = sine(440.0F, 0.5F);
    const auto second = sine(1000.0F, 0.25F);
    std::array<float, pulsevad::window_samples * 2> audio{};
    std::copy(first.begin(), first.end(), audio.begin());
    std::copy(second.begin(), second.end(), audio.begin() + pulsevad::window_samples);

    const std::array<std::size_t, 7> chunk_sizes{13, 1587, 1, 3199, 17, 1000, 583};
    std::size_t offset = 0;
    std::vector<pulsevad::WindowResult> results;
    for (const std::size_t chunk_size : chunk_sizes) {
        auto chunk_results = stream.push(std::span<const float>(audio).subspan(offset, chunk_size));
        results.insert(results.end(), chunk_results.begin(), chunk_results.end());
        offset += chunk_size;
    }
    check(offset == audio.size(), "Chunk test covers both complete windows");
    check(results.size() == 2, "Arbitrary input chunk boundaries produce two windows");
    if (results.size() == 2) {
        check(results[0].start_sample == 0 && results[0].end_sample == pulsevad::window_samples,
              "First window sample positions are exact");
        check(results[1].start_sample == pulsevad::window_samples &&
                  results[1].end_sample == pulsevad::window_samples * 2,
              "Second window sample positions are exact");
        check(std::abs(results[0].speech_probability - detector.probability(first)) < 1.0e-6F,
              "Streamed first-window score matches direct inference");
        check(std::abs(results[1].speech_probability - detector.probability(second)) < 1.0e-6F,
              "Streamed second-window score matches direct inference");
    }

    const std::array<float, 37> partial{};
    check(stream.push(partial).empty(), "Incomplete trailing data does not emit a score");
    check(stream.buffered_samples() == partial.size(), "Incomplete trailing data is retained");
    stream.reset();
    check(stream.samples_seen() == 0 && stream.buffered_samples() == 0,
          "Reset clears stream offsets and the partial window");
}

void test_stream_rejects_invalid_chunk_transactionally() {
    pulsevad::StreamingDetector stream;
    const auto input = sine(440.0F, 0.5F);
    static_cast<void>(stream.push(std::span<const float>(input).first(100)));

    std::array<float, 20> invalid{};
    invalid[10] = std::numeric_limits<float>::infinity();
    check_throws<std::invalid_argument>(
        [&] { static_cast<void>(stream.push(invalid)); },
        "Stream rejects non-finite chunks");
    check(stream.samples_seen() == 100 && stream.buffered_samples() == 100,
          "Invalid chunk does not partially mutate stream state");

    const auto result = stream.push(std::span<const float>(input).subspan(100));
    check(result.size() == 1, "Valid data can continue after a rejected chunk");
    if (result.size() == 1) {
        check(std::abs(result[0].speech_probability - 0.0076220073F) < 3.0e-5F,
              "Transactional rejection preserves pending samples");
    }
}

void test_stream_config_update_resets_pending_audio() {
    pulsevad::StreamingDetector stream;
    const auto input = sine(440.0F, 0.5F);
    static_cast<void>(stream.push(std::span<const float>(input).first(100)));

    pulsevad::Config config;
    config.speech_threshold = 0.75F;
    stream.set_config(config);
    check(stream.samples_seen() == 0 && stream.buffered_samples() == 0,
          "Changing configuration resets pending stream state");

    const auto results = stream.push(input);
    check(results.size() == 1, "Stream accepts input after reconfiguration");
    check_throws<std::invalid_argument>(
        [&] {
            pulsevad::Config invalid;
            invalid.speech_threshold = 1.1F;
            stream.set_config(invalid);
        },
        "Streaming detector rejects invalid replacement configuration");
}

void test_independent_detector_instances() {
    const auto input = sine(1000.0F, 0.25F);
    std::vector<std::future<float>> tasks;
    for (int i = 0; i < 8; ++i) {
        tasks.push_back(std::async(std::launch::async, [&input] {
            return pulsevad::Detector{}.probability(input);
        }));
    }
    for (auto& task : tasks) {
        check(std::abs(task.get() - 0.0044007250F) < 3.0e-5F,
              "Independent detector instances are safe to run concurrently");
    }
}

}  // namespace

int main() {
    std::cout << "[ RUN ] official model goldens" << std::endl;
    test_official_model_goldens();
    std::cout << "[ RUN ] official frontend goldens" << std::endl;
    test_official_frontend_goldens();
    std::cout << "[ RUN ] input validation" << std::endl;
    test_input_validation();
    std::cout << "[ RUN ] segmenter hysteresis" << std::endl;
    test_segmenter_hysteresis();
    std::cout << "[ RUN ] streaming boundaries and reset" << std::endl;
    test_streaming_boundaries_and_reset();
    std::cout << "[ RUN ] transactional stream validation" << std::endl;
    test_stream_rejects_invalid_chunk_transactionally();
    std::cout << "[ RUN ] stream configuration update" << std::endl;
    test_stream_config_update_resets_pending_audio();
    std::cout << "[ RUN ] concurrent detector instances" << std::endl;
    test_independent_detector_instances();

    if (failures != 0) {
        std::cerr << failures << " test assertion(s) failed\n";
        return 1;
    }
    std::cout << "All PulseVAD tests passed\n";
    return 0;
}
