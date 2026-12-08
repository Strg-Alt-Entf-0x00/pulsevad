#include <pulsevad/pulsevad.hpp>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    std::array<float, pulsevad::window_samples> samples{};
    constexpr double frequency_hz = 440.0;
    constexpr double amplitude = 0.25;
    constexpr double pi = 3.14159265358979323846;

    for (std::size_t sample = 0; sample < samples.size(); ++sample) {
        const double time = static_cast<double>(sample) / pulsevad::sample_rate_hz;
        samples[sample] = static_cast<float>(
            amplitude * std::sin(2.0 * pi * frequency_hz * time));
    }

    pulsevad::StreamingDetector detector;
    const auto results = detector.push(samples);
    if (results.size() != 1) {
        std::cerr << "Expected exactly one complete 200 ms window\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(6)
              << "Synthetic 440 Hz window: score="
              << results.front().speech_probability
              << ", speech=" << (results.front().is_speech ? "yes" : "no")
              << '\n'
              << "PulseVAD expects mono 16 kHz float PCM; this synthetic tone "
                 "is only an API demonstration, not a speech-quality test.\n";
}
