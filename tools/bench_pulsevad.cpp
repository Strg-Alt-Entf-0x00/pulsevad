#include <pulsevad/pulsevad.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    constexpr std::size_t warmup_windows = 20;
    constexpr std::size_t measured_windows = 500;
    std::array<float, pulsevad::window_samples> samples{};
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const double time = static_cast<double>(i) / pulsevad::sample_rate_hz;
        samples[i] = static_cast<float>(
            0.2 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * time) +
            0.1 * std::sin(2.0 * 3.14159265358979323846 * 880.0 * time));
    }

    const pulsevad::Detector detector;
    float score_sum = 0.0F;
    for (std::size_t i = 0; i < warmup_windows; ++i) {
        score_sum += detector.probability(samples);
    }

    std::vector<double> elapsed_ms;
    elapsed_ms.reserve(measured_windows);
    for (std::size_t i = 0; i < measured_windows; ++i) {
        const auto started = std::chrono::steady_clock::now();
        score_sum += detector.probability(samples);
        const auto finished = std::chrono::steady_clock::now();
        elapsed_ms.push_back(
            std::chrono::duration<double, std::milli>(finished - started).count());
    }
    std::sort(elapsed_ms.begin(), elapsed_ms.end());

    const double mean_ms =
        std::accumulate(elapsed_ms.begin(), elapsed_ms.end(), 0.0) /
        static_cast<double>(elapsed_ms.size());
    const auto percentile = [&elapsed_ms](double value) {
        const auto index = static_cast<std::size_t>(
            std::ceil(value * static_cast<double>(elapsed_ms.size()))) - 1;
        return elapsed_ms[std::min(index, elapsed_ms.size() - 1)];
    };

    std::cout << "PulseVAD 2.1k single-window benchmark (16 kHz, 200 ms input)\n"
              << "mean: " << mean_ms << " ms, p50: " << percentile(0.50)
              << " ms, p95: " << percentile(0.95)
              << " ms, p99: " << percentile(0.99) << " ms\n"
              << "real-time factor (mean): " << 200.0 / mean_ms
              << "x; score checksum: " << score_sum << '\n';
}
