#include "frontend.hpp"

#include "model_data.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>

namespace pulsevad::detail {
namespace {

constexpr int fft_size = 512;
constexpr int fft_half = fft_size / 2;
constexpr int fft_window_size = 400;
constexpr int fft_hop_size = 160;
constexpr int fft_window_offset = (fft_size - fft_window_size) / 2;
constexpr int reflect_padding = fft_size / 2;
constexpr float preemphasis_alpha = 0.97F;
constexpr double epsilon = 1.0e-5;

using Complex = std::complex<double>;

const std::array<double, fft_window_size>& hann_window() {
    static const std::array<double, fft_window_size> window = [] {
        std::array<double, fft_window_size> values{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = 0.5 - 0.5 * std::cos(
                2.0 * std::numbers::pi_v<double> * static_cast<double>(i) /
                static_cast<double>(fft_window_size));
        }
        return values;
    }();
    return window;
}

void fft(std::array<Complex, fft_size>& values) {
    for (std::size_t i = 1, j = 0; i < values.size(); ++i) {
        std::size_t bit = values.size() >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }

    for (std::size_t length = 2; length <= values.size(); length <<= 1) {
        const double angle = -2.0 * std::numbers::pi_v<double> /
                             static_cast<double>(length);
        const Complex root(std::cos(angle), std::sin(angle));
        for (std::size_t offset = 0; offset < values.size(); offset += length) {
            Complex factor(1.0, 0.0);
            const std::size_t half = length / 2;
            for (std::size_t j = 0; j < half; ++j) {
                const Complex even = values[offset + j];
                const Complex odd = values[offset + j + half] * factor;
                values[offset + j] = even + odd;
                values[offset + j + half] = even - odd;
                factor *= root;
            }
        }
    }
}

}  // namespace

void extract_features(const float* audio, Features& output) {
    if (audio == nullptr) {
        throw std::invalid_argument("PulseVAD audio window must not be null");
    }

    std::array<double, window_samples> emphasized{};
    emphasized[0] = audio[0];
    for (std::size_t i = 1; i < emphasized.size(); ++i) {
        emphasized[i] = static_cast<double>(audio[i]) -
                        static_cast<double>(preemphasis_alpha) * audio[i - 1];
    }

    double sum = 0.0;
    for (const double sample : emphasized) {
        sum += sample;
    }
    const double mean = sum / static_cast<double>(emphasized.size());

    double squared_sum = 0.0;
    for (const double sample : emphasized) {
        const double difference = sample - mean;
        squared_sum += difference * difference;
    }
    const double standard_deviation =
        std::sqrt(squared_sum / static_cast<double>(emphasized.size()));

    std::array<float, window_samples> normalized{};
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        normalized[i] = static_cast<float>(
            (emphasized[i] - mean) / (standard_deviation + epsilon));
    }

    std::array<float, window_samples + fft_size> padded{};
    for (int i = 0; i < reflect_padding; ++i) {
        padded[static_cast<std::size_t>(reflect_padding - 1 - i)] =
            normalized[static_cast<std::size_t>(1 + i)];
        padded[static_cast<std::size_t>(reflect_padding) + normalized.size() +
               static_cast<std::size_t>(i)] =
            normalized[normalized.size() - 2U - static_cast<std::size_t>(i)];
    }
    std::copy(normalized.begin(), normalized.end(), padded.begin() + reflect_padding);

    std::array<std::array<double, feature_frames>, feature_bins> log_mel{};
    const auto& window = hann_window();
    for (int frame = 0; frame < feature_frames; ++frame) {
        std::array<Complex, fft_size> spectrum{};
        const std::size_t frame_start = static_cast<std::size_t>(frame * fft_hop_size);
        for (int sample = 0; sample < fft_window_size; ++sample) {
            const std::size_t source_index =
                frame_start + static_cast<std::size_t>(fft_window_offset + sample);
            const std::size_t fft_index = static_cast<std::size_t>(fft_window_offset + sample);
            spectrum[fft_index] = Complex(
                static_cast<double>(padded[source_index]) *
                    window[static_cast<std::size_t>(sample)],
                0.0);
        }
        fft(spectrum);

        std::array<double, fft_half + 1> power{};
        for (int bin = 0; bin <= fft_half; ++bin) {
            power[static_cast<std::size_t>(bin)] =
                std::norm(spectrum[static_cast<std::size_t>(bin)]);
        }

        for (int mel_bin = 0; mel_bin < feature_bins; ++mel_bin) {
            const auto& filter = model::mel_bins[static_cast<std::size_t>(mel_bin)];
            double mel_energy = 0.0;
            for (std::size_t offset = 0; offset < filter.count; ++offset) {
                const std::size_t fft_bin =
                    static_cast<std::size_t>(filter.start) + offset;
                const std::size_t weight_index =
                    static_cast<std::size_t>(filter.offset) + offset;
                mel_energy += power[fft_bin] *
                    static_cast<double>(model::mel_weights[weight_index]);
            }
            log_mel[static_cast<std::size_t>(mel_bin)]
                   [static_cast<std::size_t>(frame)] = std::log(mel_energy + epsilon);
        }
    }

    for (int mel_bin = 0; mel_bin < feature_bins; ++mel_bin) {
        const auto& values = log_mel[static_cast<std::size_t>(mel_bin)];
        double bin_sum = 0.0;
        for (const double value : values) {
            bin_sum += value;
        }
        const double bin_mean = bin_sum / static_cast<double>(feature_frames);

        double bin_squared_sum = 0.0;
        for (const double value : values) {
            const double difference = value - bin_mean;
            bin_squared_sum += difference * difference;
        }
        const double bin_standard_deviation =
            std::sqrt(bin_squared_sum / static_cast<double>(feature_frames));

        for (int frame = 0; frame < feature_frames; ++frame) {
            output[static_cast<std::size_t>(mel_bin * feature_frames + frame)] =
                static_cast<float>(
                    (values[static_cast<std::size_t>(frame)] - bin_mean) /
                    (bin_standard_deviation + epsilon));
        }
    }
}

}  // namespace pulsevad::detail
