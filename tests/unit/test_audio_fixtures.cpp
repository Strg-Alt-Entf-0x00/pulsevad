#include <pulsevad/pulsevad.hpp>

#include "wav_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

int run(const std::filesystem::path& root) {
    if (!std::filesystem::is_directory(root)) {
        throw std::runtime_error("Audio fixture directory not found: " + root.string());
    }

    std::vector<std::filesystem::path> files;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() && entry.path().extension() == ".wav") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No WAV fixtures found under: " + root.string());
    }

    const pulsevad::Detector detector;
    std::size_t total_windows = 0;
    for (const auto& file : files) {
        const auto samples = pulsevad::examples::read_pcm16_mono_16khz_wav(file);
        const std::size_t expected_windows =
            samples.size() / pulsevad::window_samples;
        const std::size_t expected_partial =
            samples.size() % pulsevad::window_samples;
        check(expected_windows > 0, file.filename().string() + " has a full window");

        pulsevad::StreamingDetector stream;
        std::vector<pulsevad::WindowResult> results;
        constexpr std::array<std::size_t, 4> chunk_pattern{997, 1, 3201, 127};
        std::size_t sample_offset = 0;
        std::size_t chunk_index = 0;
        while (sample_offset < samples.size()) {
            const std::size_t count = std::min(
                chunk_pattern[chunk_index % chunk_pattern.size()],
                samples.size() - sample_offset);
            auto chunk_results = stream.push(
                std::span<const float>(samples).subspan(sample_offset, count));
            results.insert(
                results.end(), chunk_results.begin(), chunk_results.end());
            sample_offset += count;
            ++chunk_index;
        }

        check(results.size() == expected_windows,
              file.filename().string() + " emits exactly its complete windows");
        check(stream.samples_seen() == samples.size(),
              file.filename().string() + " stream sample offset is exact");
        check(stream.buffered_samples() == expected_partial,
              file.filename().string() + " retains only the trailing partial window");

        const std::size_t comparable = std::min(results.size(), expected_windows);
        for (std::size_t window = 0; window < comparable; ++window) {
            const std::uint64_t expected_start =
                static_cast<std::uint64_t>(window * pulsevad::window_samples);
            const std::uint64_t expected_end =
                expected_start + pulsevad::window_samples;
            check(results[window].start_sample == expected_start &&
                      results[window].end_sample == expected_end,
                  file.filename().string() + " window sample boundaries are exact");
            check(std::isfinite(results[window].speech_probability) &&
                      results[window].speech_probability >= 0.0F &&
                      results[window].speech_probability <= 1.0F,
                  file.filename().string() + " score is finite and in [0, 1]");

            const float direct = detector.probability(
                std::span<const float>(samples).subspan(
                    window * pulsevad::window_samples,
                    pulsevad::window_samples));
            check(std::abs(results[window].speech_probability - direct) < 1.0e-6F,
                  file.filename().string() +
                      " streamed score matches direct inference");
        }
        total_windows += expected_windows;
    }

    std::cout << "Validated " << files.size() << " WAV fixture(s) and "
              << total_windows
              << " full windows; every streamed score matches direct inference.\n";
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: pulsevad-audio-fixture-tests <wav-directory>\n";
        return 2;
    }
    try {
        return run(argv[1]);
    } catch (const std::exception& exception) {
        std::cerr << "FAIL: " << exception.what() << '\n';
        return 1;
    }
}
