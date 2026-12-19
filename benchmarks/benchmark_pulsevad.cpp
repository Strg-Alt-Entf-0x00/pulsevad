#include <pulsevad/pulsevad.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Options {
    fs::path model;
    fs::path corpus;
    int repeats = 500;
};

void printUsage() {
    std::cout
        << "Usage: pulsevad-benchmark --model <model.pulsevad> [--corpus-dir <dir>] [--repeats N]\n"
        << "  --model          PulseVAD runtime model file (required)\n"
        << "  --corpus-dir     Optional WAV corpus directory\n"
        << "  --repeats        Synthetic windows per repeat (1..10000, default 500)\n";
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            printUsage();
            throw 0;
        }
        if (argument == "--model" || argument == "--corpus-dir" || argument == "--repeats") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value for " + std::string(argument));
            }
            if (argument == "--model") {
                options.model = argv[index];
            } else if (argument == "--corpus-dir") {
                options.corpus = argv[index];
            } else {
                options.repeats = std::stoi(argv[index]);
                if (options.repeats < 1 || options.repeats > 10000) {
                    throw std::invalid_argument("--repeats must be in range 1..10000");
                }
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
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const float time =
            static_cast<float>(index) / static_cast<float>(pulsevad::sample_rate_hz);
        const float noise =
            0.015f * static_cast<float>((seed * 1103515245 + static_cast<int>(index) * 12345) % 65536) /
            32768.0f;
        samples[index] =
            0.28f * std::sin(2.0f * std::numbers::pi_v<float> * 220.0f * time) +
            0.12f * std::sin(2.0f * std::numbers::pi_v<float> * 1040.0f * time) +
            noise;
    }
    return samples;
}

double percentile(std::vector<double> values, double quantile) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const auto index = static_cast<std::size_t>(
        quantile * static_cast<double>(values.size())) ;
    return values[std::min(index, values.size() - 1)];
}

std::vector<float> readPcm16MonoWav(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open WAV: " + path.string());
    }
    char header[12]{};
    file.read(header, sizeof(header));
    if (std::memcmp(header, "RIFF", 4) != 0 || std::memcmp(header + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("Not a RIFF/WAVE file: " + path.string());
    }
    std::uint16_t format = 0;
    std::uint16_t channels = 0;
    std::uint32_t sampleRate = 0;
    std::uint16_t bitsPerSample = 0;
    std::uint64_t dataOffset = 0;
    std::uint64_t dataSize = 0;
    while (file) {
        char chunkId[4]{};
        std::uint32_t chunkSize = 0;
        file.read(chunkId, 4);
        file.read(reinterpret_cast<char*>(&chunkSize), 4);
        if (!file) {
            break;
        }
        if (std::memcmp(chunkId, "fmt ", 4) == 0) {
            if (chunkSize < 16) {
                throw std::runtime_error("Invalid WAV fmt chunk: " + path.string());
            }
            file.read(reinterpret_cast<char*>(&format), 2);
            file.read(reinterpret_cast<char*>(&channels), 2);
            file.read(reinterpret_cast<char*>(&sampleRate), 4);
            file.seekg(6, std::ios::cur);
            file.read(reinterpret_cast<char*>(&bitsPerSample), 2);
            if (chunkSize > 16) {
                file.seekg(static_cast<std::streamoff>(chunkSize - 16), std::ios::cur);
            }
        } else if (std::memcmp(chunkId, "data", 4) == 0) {
            dataOffset = static_cast<std::uint64_t>(file.tellg());
            dataSize = chunkSize;
            break;
        } else {
            file.seekg(chunkSize, std::ios::cur);
        }
    }
    if (format != 1 || channels != 1 || sampleRate != pulsevad::sample_rate_hz ||
        bitsPerSample != 16 || dataSize == 0) {
        throw std::runtime_error(
            "Corpus WAV must be PCM16 mono 16000 Hz: " + path.string());
    }
    file.seekg(static_cast<std::streamoff>(dataOffset), std::ios::beg);
    const std::size_t frameCount = dataSize / 2;
    std::vector<std::int16_t> pcm(frameCount);
    file.read(reinterpret_cast<char*>(pcm.data()), static_cast<std::streamsize>(dataSize));
    std::vector<float> samples(frameCount);
    for (std::size_t index = 0; index < frameCount; ++index) {
        samples[index] = static_cast<float>(pcm[index]) / 32768.0f;
    }
    return samples;
}

} // namespace

int main(int argc, char** argv) try {
    Options options;
    try {
        options = parseOptions(argc, argv);
    } catch (int exitCode) {
        return exitCode;
    }
    if (!fs::is_regular_file(options.model)) {
        throw std::runtime_error("Model file not found: " + options.model.string());
    }
    if (!options.corpus.empty() && !fs::is_directory(options.corpus)) {
        throw std::runtime_error("Corpus directory not found: " + options.corpus.string());
    }

    pulsevad::Detector detector(options.model);
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(options.repeats));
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
    const double meanRtf = meanMs / (audioSeconds * 1000.0 / static_cast<double>(windowCount));

    std::cout << "PulseVAD benchmark\n"
              << "Model: " << options.model << "\n"
              << "Synthetic windows: " << windowCount << "\n"
              << "Mean: " << meanMs << " ms/window\n"
              << "p95: " << percentile(timings, 0.95) << " ms/window\n"
              << "Mean RTF: " << meanRtf << "\n"
              << "Mean probability: "
              << probabilitySum / static_cast<double>(timings.size()) << "\n";
    if (!options.corpus.empty()) {
        std::size_t corpusFiles = 0;
        std::size_t corpusWindows = 0;
        double corpusMs = 0.0;
        for (const fs::directory_entry& entry :
             fs::recursive_directory_iterator(options.corpus)) {
            if (!entry.is_regular_file() ||
                entry.path().extension() != ".wav") {
                continue;
            }
            const std::vector<float> samples = readPcm16MonoWav(entry.path());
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
        std::cout << "Corpus: " << options.corpus << "\n"
                  << "Corpus files: " << corpusFiles << "\n"
                  << "Corpus windows: " << corpusWindows << "\n"
                  << "Corpus mean: "
                  << (corpusWindows == 0 ? 0.0 : corpusMs / static_cast<double>(corpusWindows))
                  << " ms/window\n";
    }
    return 0;
} catch (const std::invalid_argument& error) {
    std::cerr << "pulsevad-benchmark: " << error.what() << '\n';
    printUsage();
    return 2;
} catch (const std::exception& error) {
    std::cerr << "pulsevad-benchmark: " << error.what() << '\n';
    return 1;
}
