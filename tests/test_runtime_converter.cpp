#include <pulsevad/converter.hpp>
#include <pulsevad/pulsevad.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::array<float, pulsevad::window_samples> sine(float frequency, float amplitude) {
    std::array<float, pulsevad::window_samples> samples{};
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const double phase = 2.0 * 3.14159265358979323846 *
            static_cast<double>(frequency) * static_cast<double>(index) /
            static_cast<double>(pulsevad::sample_rate_hz);
        samples[index] = static_cast<float>(amplitude * std::sin(phase));
    }
    return samples;
}

std::vector<char> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read test output");
    return std::vector<char>(
        (std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 4, "expected checkpoint, filterbank, and output model paths");
        const std::filesystem::path checkpoint(argv[1]);
        const std::filesystem::path filterbank(argv[2]);
        const std::filesystem::path output(argv[3]);
        std::error_code ignored;
        std::filesystem::remove(output, ignored);

        pulsevad::convert_official_model({checkpoint, filterbank, output});
        require(std::filesystem::file_size(output) > 1024U,
                "converter emitted an unexpectedly small runtime model");

        const pulsevad::Detector embedded;
        const pulsevad::Detector converted(output);
        const std::array<std::array<float, pulsevad::window_samples>, 3> inputs{{
            {},
            sine(440.0F, 0.5F),
            sine(1000.0F, 0.25F),
        }};
        for (const auto& input : inputs) {
            require(std::abs(embedded.probability(input) - converted.probability(input)) < 1.0e-7F,
                    "runtime-loaded checkpoint differs from embedded upstream weights");
        }

        pulsevad::StreamingDetector stream(output);
        const auto first_result = stream.push(inputs[1]);
        require(first_result.size() == 1 &&
                    std::abs(first_result.front().speech_probability -
                             converted.probability(inputs[1])) < 1.0e-7F,
                "StreamingDetector did not use the runtime-loaded model");

        const std::vector<char> before = read_bytes(output);
        bool overwrite_rejected = false;
        try {
            pulsevad::convert_official_model({checkpoint, filterbank, output});
        } catch (const std::exception&) {
            overwrite_rejected = true;
        }
        require(overwrite_rejected, "converter overwrote an existing model");
        require(read_bytes(output) == before, "existing runtime model changed after rejected overwrite");

        std::filesystem::remove(output, ignored);
        std::cout << "Official PulseVAD checkpoint conversion and runtime loading passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
