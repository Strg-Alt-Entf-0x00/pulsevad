#include <pulsevad/pulsevad.hpp>

#include "wav_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\r\n") == std::string::npos) {
        return value;
    }
    std::string escaped = "\"";
    for (const char character : value) {
        if (character == '"') {
            escaped += "\"\"";
        } else {
            escaped += character;
        }
    }
    return escaped + '"';
}

int run(const std::filesystem::path& input_path) {
    std::error_code error;
    const std::filesystem::path input =
        std::filesystem::weakly_canonical(input_path, error);
    if (error || !std::filesystem::exists(input)) {
        throw std::runtime_error("Input path does not exist: " + input_path.string());
    }

    std::filesystem::path root = input;
    std::vector<std::filesystem::path> paths;
    if (std::filesystem::is_regular_file(input)) {
        paths.push_back(input);
        root = input.parent_path();
    } else if (std::filesystem::is_directory(input)) {
        for (std::filesystem::recursive_directory_iterator it(input), end; it != end; ++it) {
            if (it->is_regular_file() && it->path().extension() == ".wav") {
                paths.push_back(it->path());
            }
        }
    } else {
        throw std::runtime_error("Input must be a WAV file or directory: " + input.string());
    }
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) {
        throw std::runtime_error("No .wav files found under: " + input.string());
    }

    const pulsevad::Detector detector;
    constexpr std::size_t warmup_windows = 20;
    const std::vector<float> warmup_samples =
        pulsevad::examples::read_pcm16_mono_16khz_wav(paths.front());
    const std::size_t warmup_count = std::min(
        warmup_windows, warmup_samples.size() / pulsevad::window_samples);
    if (warmup_count == 0) {
        throw std::runtime_error(
            "WAV contains no full 200 ms inference window: " + paths.front().string());
    }
    for (std::size_t i = 0; i < warmup_count; ++i) {
        const std::span<const float> window(
            warmup_samples.data() + i * pulsevad::window_samples,
            pulsevad::window_samples);
        static_cast<void>(detector.probability(window));
    }

    std::cout << "file,window_index,start_sample,score,inference_ms\n"
              << std::setprecision(9);
    std::size_t total_windows = 0;
    for (const auto& path : paths) {
        const std::vector<float> samples =
            pulsevad::examples::read_pcm16_mono_16khz_wav(path);
        const std::size_t windows =
            samples.size() / pulsevad::window_samples;
        if (windows == 0) {
            throw std::runtime_error(
                "WAV contains no full 200 ms inference window: " + path.string());
        }
        const std::string name = path.lexically_relative(root).generic_string();
        for (std::size_t i = 0; i < windows; ++i) {
            const std::span<const float> window(
                samples.data() + i * pulsevad::window_samples,
                pulsevad::window_samples);
            const auto started = std::chrono::steady_clock::now();
            const float score = detector.probability(window);
            const auto finished = std::chrono::steady_clock::now();
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(finished - started).count();
            std::cout << csv_escape(name) << ',' << i << ','
                      << i * pulsevad::window_samples << ',' << score << ','
                      << elapsed_ms << '\n';
        }
        total_windows += windows;
    }
    std::cerr << "Evaluated " << paths.size() << " WAV file(s), " << total_windows
              << " full 200 ms windows; incomplete trailing samples were omitted.\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: pulsevad-corpus-bench <wav-file-or-directory>\n";
        return 2;
    }
    try {
        return run(argv[1]);
    } catch (const std::exception& exception) {
        std::cerr << "error: " << exception.what() << '\n';
        return 1;
    }
}
