#include <pulsevad/pulsevad.hpp>

#include "wav_reader.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <numbers>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef PULSEVAD_BENCHMARK_VERSION
#define PULSEVAD_BENCHMARK_VERSION "unknown"
#endif
#ifndef PULSEVAD_BENCHMARK_COMPILER
#define PULSEVAD_BENCHMARK_COMPILER "unknown"
#endif
#ifndef PULSEVAD_BENCHMARK_REVISION
#define PULSEVAD_BENCHMARK_REVISION "unknown"
#endif
#ifndef PULSEVAD_BENCHMARK_DIRTY
#define PULSEVAD_BENCHMARK_DIRTY "unknown"
#endif
#ifndef PULSEVAD_BENCHMARK_BUILD_TYPE
#define PULSEVAD_BENCHMARK_BUILD_TYPE "unknown"
#endif

namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Options {
    fs::path model;
    fs::path corpus;
    fs::path output;
    int repeats = 500;
    int warmups = 20;
    bool showHelp = false;
};

void printUsage() {
    std::cout
        << "Usage: pulsevad-benchmark --model <model.pulsevad> [--corpus-dir <dir>] [--repeats N]\n"
        << "  --model          PulseVAD runtime model file (required)\n"
        << "  --corpus-dir     Optional WAV corpus directory\n"
        << "  --repeats        Timed synthetic windows (1..10000, default 500)\n"
        << "  --warmups        Untimed synthetic windows (0..10000, default 20)\n"
        << "  --output         New JSON report path\n";
}

int parseBoundedInteger(std::string_view text, int minimum, int maximum,
                        std::string_view option) {
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        value < minimum || value > maximum) {
        throw std::invalid_argument(std::string(option) + " must be in range " +
                                    std::to_string(minimum) + ".." +
                                    std::to_string(maximum));
    }
    return value;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            options.showHelp = true;
            return options;
        }
        if (argument == "--model" || argument == "--corpus-dir" ||
            argument == "--repeats" || argument == "--warmups" ||
            argument == "--output") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value for " + std::string(argument));
            }
            if (argument == "--model") {
                options.model = argv[index];
            } else if (argument == "--corpus-dir") {
                options.corpus = argv[index];
            } else if (argument == "--warmups") {
                options.warmups = parseBoundedInteger(argv[index], 0, 10000, argument);
            } else if (argument == "--output") {
                options.output = argv[index];
            } else {
                options.repeats = parseBoundedInteger(argv[index], 1, 10000, argument);
            }
        } else {
            throw std::invalid_argument("unknown option: " + std::string(argument));
        }
    }
    if (options.model.empty()) {
        throw std::invalid_argument("--model is required");
    }
    return options;
}

std::vector<float> makeSyntheticWindow(int seed) {
    std::vector<float> samples(pulsevad::window_samples);
    std::uint32_t noiseState = 0x9E3779B9u ^ static_cast<std::uint32_t>(seed);
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const float time =
            static_cast<float>(index) / static_cast<float>(pulsevad::sample_rate_hz);
        noiseState ^= noiseState << 13;
        noiseState ^= noiseState >> 17;
        noiseState ^= noiseState << 5;
        const float noise =
            0.015f * static_cast<float>(noiseState & 0xFFFFu) / 32768.0f;
        samples[index] =
            0.28f * std::sin(2.0f * std::numbers::pi_v<float> * 220.0f * time) +
            0.12f * std::sin(2.0f * std::numbers::pi_v<float> * 1040.0f * time) +
            noise;
    }
    return samples;
}

double percentile(std::vector<double> values, double quantile) {
    if (values.empty()) {
        throw std::invalid_argument("percentile requires at least one sample");
    }
    if (!std::isfinite(quantile) || quantile < 0.0 || quantile > 1.0) {
        throw std::invalid_argument("percentile quantile must be in [0, 1]");
    }
    std::sort(values.begin(), values.end());
    const auto rank = static_cast<std::size_t>(
        std::ceil(quantile * static_cast<double>(values.size())));
    return values[std::max<std::size_t>(rank, 1) - 1];
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 == 0
        ? (values[middle - 1] + values[middle]) * 0.5
        : values[middle];
}

double standardDeviation(const std::vector<double>& values, double mean) {
    if (values.size() < 2) {
        return 0.0;
    }
    double sumSquared = 0.0;
    for (const double value : values) {
        const double delta = value - mean;
        sumSquared += delta * delta;
    }
    return std::sqrt(sumSquared / static_cast<double>(values.size() - 1));
}

std::string jsonEscape(std::string_view value) {
    std::ostringstream escaped;
    escaped.imbue(std::locale::classic());
    for (const unsigned char character : value) {
        switch (character) {
        case '"': escaped << "\\\""; break;
        case '\\': escaped << "\\\\"; break;
        case '\b': escaped << "\\b"; break;
        case '\f': escaped << "\\f"; break;
        case '\n': escaped << "\\n"; break;
        case '\r': escaped << "\\r"; break;
        case '\t': escaped << "\\t"; break;
        default:
            if (character < 0x20) {
                escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(character) << std::dec;
            } else {
                escaped << static_cast<char>(character);
            }
        }
    }
    return escaped.str();
}

std::string utcRunId() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch());
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &time);
#else
    gmtime_r(&time, &utc);
#endif
    std::ostringstream result;
    result.imbue(std::locale::classic());
    result << std::put_time(&utc, "%Y%m%dT%H%M%S")
           << std::setw(3) << std::setfill('0')
           << (milliseconds.count() % 1000) << 'Z';
    return result.str();
}

std::string utcTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch());
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &time);
#else
    gmtime_r(&time, &utc);
#endif
    std::ostringstream result;
    result.imbue(std::locale::classic());
    result << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S")
           << '.' << std::setw(3) << std::setfill('0')
           << (milliseconds.count() % 1000) << 'Z';
    return result.str();
}

std::string architectureName() {
#if defined(_M_X64) || defined(__x86_64__)
    return "x86_64";
#elif defined(_M_IX86) || defined(__i386__)
    return "x86";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#else
    return "unknown";
#endif
}

std::string operatingSystemName() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

fs::path writeReport(
    const Options& options, double modelLoadMs,
    const std::vector<double>& warmupMs, const std::vector<double>& timings,
    double probabilityMean, std::size_t modelBytes,
    std::size_t corpusFiles, std::size_t corpusWindows, double corpusMs,
    const std::string& runId, const std::string& startedAt) {
    fs::path output = options.output;
    if (output.empty()) {
        output = fs::current_path() / ".data" / "benchmarks" / "pulsevad" /
            runId / "report.json";
    }
    if (fs::exists(output)) {
        throw std::runtime_error("Refusing to overwrite benchmark report: " +
                                 output.string());
    }
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }

    const double mean = std::accumulate(timings.begin(), timings.end(), 0.0) /
        static_cast<double>(timings.size());
    const double stddev = standardDeviation(timings, mean);
    const auto bounds = std::minmax_element(timings.begin(), timings.end());
    std::ostringstream report;
    report.imbue(std::locale::classic());
    report << std::setprecision(17)
           << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"benchmark\": \"pulsevad.inference\",\n"
           << "  \"run_id\": \"" << runId << "\",\n"
           << "  \"started_at_utc\": \"" << startedAt << "\",\n"
           << "  \"completed_at_utc\": \"" << utcTimestamp() << "\",\n"
           << "  \"workload\": {\"sample_rate_hz\": "
           << pulsevad::sample_rate_hz << ", \"window_samples\": "
           << pulsevad::window_samples << ", \"warmups\": " << options.warmups
           << ", \"measured_samples\": " << options.repeats << "},\n"
           << "  \"environment\": {\"os\": \"" << operatingSystemName()
           << "\", \"architecture\": \"" << architectureName()
           << "\", \"logical_cpu_count\": " << std::thread::hardware_concurrency()
           << "},\n"
           << "  \"software\": {\"version\": \"" << PULSEVAD_BENCHMARK_VERSION
           << "\", \"compiler\": \"" << jsonEscape(PULSEVAD_BENCHMARK_COMPILER)
           << "\", \"build_type\": \"" << PULSEVAD_BENCHMARK_BUILD_TYPE
           << "\", \"source_revision\": \"" << PULSEVAD_BENCHMARK_REVISION
           << "\", \"source_tree_dirty\": \"" << PULSEVAD_BENCHMARK_DIRTY
           << "\", \"clock\": \"std::chrono::steady_clock\"},\n"
           << "  \"inputs\": {\"model_path\": \""
           << jsonEscape(options.model.string()) << "\", \"model_size_bytes\": "
           << modelBytes << ", \"synthetic_audio\": true},\n"
           << "  \"measurements\": {\n"
           << "    \"model_load_ms\": " << modelLoadMs
           << ",\n    \"warmup_ms\": [";
    for (std::size_t index = 0; index < warmupMs.size(); ++index) {
        report << (index == 0 ? "" : ", ") << warmupMs[index];
    }
    report << "],\n    \"inference_ms\": [";
    for (std::size_t index = 0; index < timings.size(); ++index) {
        report << (index == 0 ? "" : ", ") << timings[index];
    }
    report << "],\n    \"summary\": {\"count\": " << timings.size()
           << ", \"mean_ms\": " << mean
           << ", \"median_ms\": " << median(timings)
           << ", \"p95_nearest_rank_ms\": " << percentile(timings, 0.95)
           << ", \"p99_nearest_rank_ms\": " << percentile(timings, 0.99)
           << ", \"stddev_ms\": " << stddev
           << ", \"min_ms\": " << *bounds.first
           << ", \"max_ms\": " << *bounds.second
           << ", \"realtime_factor\": "
           << (pulsevad::window_samples * 1000.0 /
               pulsevad::sample_rate_hz / mean)
           << ", \"mean_probability\": " << probabilityMean << "}";
    if (!options.corpus.empty()) {
        report << ",\n    \"corpus\": {\"path\": \""
               << jsonEscape(options.corpus.string()) << "\", \"files\": "
               << corpusFiles << ", \"complete_windows\": " << corpusWindows
               << ", \"processed_audio_seconds\": "
               << (static_cast<double>(corpusWindows) * pulsevad::window_samples /
                   pulsevad::sample_rate_hz)
               << ", \"total_inference_ms\": " << corpusMs
               << ", \"mean_ms_per_window\": "
               << corpusMs / static_cast<double>(corpusWindows)
               << ", \"realtime_factor\": "
               << (corpusMs == 0.0 ? 0.0 :
                   (static_cast<double>(corpusWindows) * pulsevad::window_samples *
                    1000.0 / pulsevad::sample_rate_hz) / corpusMs)
               << "}";
    }
    report << "\n  }\n}\n";

    std::ofstream file(output, std::ios::binary | std::ios::out);
    if (!file) {
        throw std::runtime_error("Could not create benchmark report: " +
                                 output.string());
    }
    file << report.str();
    file.close();
    if (!file) {
        throw std::runtime_error("Could not write benchmark report: " +
                                 output.string());
    }
    return output;
}

} // namespace

int main(int argc, char** argv) try {
    const Options options = parseOptions(argc, argv);
    if (options.showHelp) {
        printUsage();
        return 0;
    }
    if (!fs::is_regular_file(options.model)) {
        throw std::runtime_error("Model file not found: " + options.model.string());
    }
    if (!options.corpus.empty() && !fs::is_directory(options.corpus)) {
        throw std::runtime_error("Corpus directory not found: " + options.corpus.string());
    }

    const std::string runId = utcRunId();
    const std::string startedAt = utcTimestamp();
    const auto modelLoadStart = Clock::now();
    pulsevad::Detector detector(options.model);
    const double modelLoadMs =
        std::chrono::duration<double, std::milli>(Clock::now() - modelLoadStart).count();
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(options.repeats));
    std::vector<double> warmupTimings;
    warmupTimings.reserve(static_cast<std::size_t>(options.warmups));
    for (int warmup = 0; warmup < options.warmups; ++warmup) {
        const std::vector<float> window = makeSyntheticWindow(warmup);
        const auto start = Clock::now();
        (void)detector.probability(std::span<const float>(window.data(), window.size()));
        warmupTimings.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    double probabilitySum = 0.0;
    for (int repeat = 0; repeat < options.repeats; ++repeat) {
        const std::vector<float> window = makeSyntheticWindow(repeat);
        const auto start = Clock::now();
        const float probability =
            detector.probability(std::span<const float>(window.data(), window.size()));
        const auto end = Clock::now();
        timings.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        probabilitySum += probability;
    }

    const double meanMs = std::accumulate(timings.begin(), timings.end(), 0.0) /
        static_cast<double>(timings.size());
    const std::size_t windowCount = static_cast<std::size_t>(options.repeats);
    const double audioSeconds =
        static_cast<double>(windowCount) * pulsevad::window_samples /
        static_cast<double>(pulsevad::sample_rate_hz);
    const double meanRtf =
        meanMs == 0.0 ? 0.0 :
        (audioSeconds * 1000.0 / static_cast<double>(windowCount)) / meanMs;

    std::cout << "PulseVAD benchmark\n"
              << "Model: " << options.model << "\n"
              << "Model load: " << modelLoadMs << " ms\n"
              << "Warm-up windows: " << options.warmups << "\n"
              << "Timed synthetic windows: " << windowCount << "\n"
              << "Mean: " << meanMs << " ms/window\n"
              << "p50: " << median(timings) << " ms/window\n"
              << "p95: " << percentile(timings, 0.95) << " ms/window\n"
              << "p99: " << percentile(timings, 0.99) << " ms/window\n"
              << "Stddev: " << standardDeviation(timings, meanMs) << " ms\n"
              << "Mean RTF: " << meanRtf << "x\n"
              << "Mean probability: "
              << probabilitySum / static_cast<double>(timings.size()) << "\n";
    std::size_t corpusFiles = 0;
    std::size_t corpusWindows = 0;
    double corpusMs = 0.0;
    if (!options.corpus.empty()) {
        std::vector<fs::path> corpusPaths;
        for (const fs::directory_entry& entry : fs::recursive_directory_iterator(options.corpus)) {
            if (entry.is_regular_file() && entry.path().extension() == ".wav") {
                corpusPaths.push_back(entry.path());
            }
        }
        std::sort(corpusPaths.begin(), corpusPaths.end());
        for (const fs::path& path : corpusPaths) {
            const std::vector<float> samples =
                pulsevad::examples::read_pcm16_mono_16khz_wav(path);
            for (std::size_t offset = 0;
                 offset + pulsevad::window_samples <= samples.size();
                 offset += pulsevad::window_samples) {
                const auto start = Clock::now();
                (void)detector.probability(std::span<const float>(
                    samples.data() + offset, pulsevad::window_samples));
                const auto end = Clock::now();
                corpusMs += std::chrono::duration<double, std::milli>(end - start).count();
                ++corpusWindows;
            }
            ++corpusFiles;
        }
        if (corpusFiles == 0) {
            throw std::runtime_error("No WAV files found in corpus directory");
        }
        if (corpusWindows == 0) {
            throw std::runtime_error(
                "Corpus WAV files contain no complete 200 ms inference windows");
        }
        std::cout << "Corpus: " << options.corpus << "\n"
                  << "Corpus files: " << corpusFiles << "\n"
                  << "Corpus windows: " << corpusWindows << "\n"
                  << "Corpus mean: "
                  << (corpusMs / static_cast<double>(corpusWindows))
                  << " ms/window\n"
                  << "Corpus real-time factor: "
                  << (corpusMs == 0.0 ? 0.0 :
                      (static_cast<double>(corpusWindows) * pulsevad::window_samples *
                       1000.0 / pulsevad::sample_rate_hz) / corpusMs)
                  << "x\n";
    }

    const fs::path report = writeReport(
        options, modelLoadMs, warmupTimings, timings,
        probabilitySum / static_cast<double>(timings.size()),
        static_cast<std::size_t>(fs::file_size(options.model)),
        corpusFiles, corpusWindows, corpusMs, runId, startedAt);
    std::cout << "JSON report: " << report.string() << '\n';
    return 0;
} catch (const std::invalid_argument& error) {
    std::cerr << "pulsevad-benchmark: " << error.what() << '\n';
    printUsage();
    return 2;
} catch (const std::exception& error) {
    std::cerr << "pulsevad-benchmark: " << error.what() << '\n';
    return 1;
}
