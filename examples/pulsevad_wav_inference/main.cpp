#include <pulsevad/pulsevad.hpp>

#include "wav_reader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct FileSummary {
    std::string category;
    std::string filename;
    double duration_seconds = 0.0;
    std::size_t windows = 0;
    std::size_t partial_samples = 0;
    double mean_probability = 0.0;
    float maximum_probability = 0.0F;
    std::array<double, 3> threshold_fractions{};
    std::vector<double> inference_ms;
};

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
    escaped += '"';
    return escaped;
}

FileSummary evaluate_file(
    const std::filesystem::path& root,
    const std::filesystem::path& file) {
    const std::vector<float> samples =
        pulsevad::examples::read_pcm16_mono_16khz_wav(file);
    FileSummary summary;
    summary.category = file.parent_path().lexically_relative(root).generic_string();
    if (summary.category.empty()) {
        summary.category = ".";
    }
    summary.filename = file.filename().string();
    summary.duration_seconds =
        static_cast<double>(samples.size()) / pulsevad::sample_rate_hz;
    summary.windows = samples.size() / pulsevad::window_samples;
    summary.partial_samples = samples.size() % pulsevad::window_samples;
    if (summary.windows == 0) {
        throw std::runtime_error(
            "WAV contains no full 200 ms inference window: " + file.string());
    }

    constexpr std::array<float, 3> thresholds{0.3F, 0.5F, 0.7F};
    pulsevad::Detector detector;
    double probability_sum = 0.0;
    summary.inference_ms.reserve(summary.windows);
    for (std::size_t window = 0; window < summary.windows; ++window) {
        const auto start = samples.begin() +
            static_cast<std::ptrdiff_t>(window * pulsevad::window_samples);
        const std::span<const float> input(
            samples.data() + window * pulsevad::window_samples,
            pulsevad::window_samples);
        const auto begin = std::chrono::steady_clock::now();
        const float probability = detector.probability(input);
        const auto end = std::chrono::steady_clock::now();

        summary.inference_ms.push_back(
            std::chrono::duration<double, std::milli>(end - begin).count());
        probability_sum += probability;
        summary.maximum_probability = std::max(summary.maximum_probability, probability);
        for (std::size_t index = 0; index < thresholds.size(); ++index) {
            if (probability >= thresholds[index]) {
                summary.threshold_fractions[index] += 1.0;
            }
        }
    }

    summary.mean_probability = probability_sum / static_cast<double>(summary.windows);
    for (double& fraction : summary.threshold_fractions) {
        fraction /= static_cast<double>(summary.windows);
    }
    return summary;
}

double percentile(std::vector<double> values, double quantile) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const auto index = static_cast<std::size_t>(
        std::ceil(quantile * static_cast<double>(values.size()))) - 1U;
    return values[std::min(index, values.size() - 1U)];
}

void print_header() {
    std::cout << "category,file,duration_s,windows,partial_samples,mean_score,"
                 "max_score,share_ge_0.30,share_ge_0.50,share_ge_0.70,"
                 "inference_mean_ms,inference_p95_ms,rtf_mean\n";
}

void print_summary(const FileSummary& summary) {
    const double mean_ms = std::accumulate(
        summary.inference_ms.begin(), summary.inference_ms.end(), 0.0) /
        static_cast<double>(summary.inference_ms.size());
    const double real_time_factor =
        summary.inference_ms.empty() || mean_ms == 0.0 ? 0.0 : 200.0 / mean_ms;

    std::cout << csv_escape(summary.category) << ','
              << csv_escape(summary.filename) << ','
              << std::fixed << std::setprecision(3) << summary.duration_seconds << ','
              << summary.windows << ',' << summary.partial_samples << ','
              << std::setprecision(6) << summary.mean_probability << ','
              << summary.maximum_probability << ','
              << summary.threshold_fractions[0] << ','
              << summary.threshold_fractions[1] << ','
              << summary.threshold_fractions[2] << ','
              << std::setprecision(4) << mean_ms << ','
              << percentile(summary.inference_ms, 0.95) << ','
              << std::setprecision(1) << real_time_factor << '\n';
}

int run(const std::filesystem::path& input_path) {
    std::error_code error;
    const std::filesystem::path input =
        std::filesystem::weakly_canonical(input_path, error);
    if (error || !std::filesystem::exists(input)) {
        throw std::runtime_error("Input path does not exist: " + input_path.string());
    }

    std::vector<std::filesystem::path> files;
    std::filesystem::path root = input;
    if (std::filesystem::is_regular_file(input)) {
        files.push_back(input);
        root = input.parent_path();
    } else if (std::filesystem::is_directory(input)) {
        for (std::filesystem::recursive_directory_iterator it(input), end; it != end; ++it) {
            if (it->is_regular_file() && it->path().extension() == ".wav") {
                files.push_back(it->path());
            }
        }
    } else {
        throw std::runtime_error("Input must be a WAV file or directory: " + input.string());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .wav files found under: " + input.string());
    }

    print_header();
    std::vector<double> all_inference_ms;
    std::size_t total_windows = 0;
    std::size_t total_partial_samples = 0;
    double total_probability = 0.0;
    float maximum_probability = 0.0F;
    std::array<std::size_t, 3> threshold_counts{};
    constexpr std::array<float, 3> thresholds{0.3F, 0.5F, 0.7F};

    for (const auto& file : files) {
        const FileSummary summary = evaluate_file(root, file);
        print_summary(summary);
        total_windows += summary.windows;
        total_partial_samples += summary.partial_samples;
        total_probability += summary.mean_probability *
            static_cast<double>(summary.windows);
        maximum_probability = std::max(maximum_probability, summary.maximum_probability);
        all_inference_ms.insert(
            all_inference_ms.end(),
            summary.inference_ms.begin(),
            summary.inference_ms.end());
        for (std::size_t index = 0; index < thresholds.size(); ++index) {
            threshold_counts[index] += static_cast<std::size_t>(
                std::llround(summary.threshold_fractions[index] *
                             static_cast<double>(summary.windows)));
        }
    }

    const double mean_ms = std::accumulate(
        all_inference_ms.begin(), all_inference_ms.end(), 0.0) /
        static_cast<double>(all_inference_ms.size());
    std::cerr << "Evaluated " << files.size() << " WAV file(s), " << total_windows
              << " full windows, " << total_partial_samples
              << " trailing sample(s) not classified.\n"
              << "Overall: mean score "
              << total_probability / static_cast<double>(total_windows)
              << ", max score " << maximum_probability
              << ", share >=0.30/0.50/0.70: "
              << static_cast<double>(threshold_counts[0]) / total_windows << '/'
              << static_cast<double>(threshold_counts[1]) / total_windows << '/'
              << static_cast<double>(threshold_counts[2]) / total_windows << '\n'
              << "Inference: mean " << mean_ms << " ms, p95 "
              << percentile(all_inference_ms, 0.95) << " ms, mean RTF "
              << 200.0 / mean_ms << "x.\n"
              << "Scores are per non-overlapping 200 ms window. Threshold shares "
                 "are descriptive, not accuracy metrics without frame-level labels.\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "Usage: pulsevad-wav-inference [wav-file-or-directory]\n";
        return 2;
    }
    const std::filesystem::path input =
        argc == 2 ? std::filesystem::path(argv[1])
                  : std::filesystem::path(".data/raw/audio");
    try {
        return run(input);
    } catch (const std::exception& exception) {
        std::cerr << "error: " << exception.what() << '\n';
        return 1;
    }
}
