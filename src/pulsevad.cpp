#include <pulsevad/pulsevad.hpp>

#include "frontend.hpp"
#include "inference.hpp"
#include "model.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace pulsevad {
namespace {

void validate_config(const Config& config) {
    if (!std::isfinite(config.speech_threshold) ||
        config.speech_threshold < 0.0F || config.speech_threshold > 1.0F) {
        throw std::invalid_argument("PulseVAD speech threshold must be finite and in [0, 1]");
    }
    if (config.minimum_speech_duration.count() < 0 ||
        config.minimum_silence_duration.count() < 0) {
        throw std::invalid_argument("PulseVAD minimum speech/silence durations must be non-negative");
    }
}

void validate_samples(std::span<const float> samples) {
    for (const float sample : samples) {
        if (!std::isfinite(sample)) {
            throw std::invalid_argument("PulseVAD audio samples must all be finite");
        }
    }
}

std::chrono::milliseconds saturating_add(
    std::chrono::milliseconds left,
    std::chrono::milliseconds right) noexcept {
    using Rep = std::chrono::milliseconds::rep;
    const Rep maximum = std::numeric_limits<Rep>::max();
    if (left.count() > maximum - right.count()) {
        return std::chrono::milliseconds::max();
    }
    return left + right;
}

}  // namespace

Detector::Detector() : model_(detail::embedded_model()) {}

Detector::Detector(const std::filesystem::path& model_file)
    : model_(detail::load_model_file(model_file)) {}

float Detector::probability(std::span<const float> mono_16khz_window) const {
    if (mono_16khz_window.size() != window_samples) {
        throw std::invalid_argument("PulseVAD requires exactly 3200 mono samples at 16 kHz");
    }
    validate_samples(mono_16khz_window);

    detail::Features features{};
    detail::extract_features(mono_16khz_window.data(), features, *model_);
    return detail::infer_probability(features, *model_);
}

SpeechSegmenter::SpeechSegmenter(Config config) : config_(config) {
    validate_config(config_);
}

bool SpeechSegmenter::push(float speech_probability) {
    if (!std::isfinite(speech_probability) ||
        speech_probability < 0.0F || speech_probability > 1.0F) {
        throw std::invalid_argument("PulseVAD probability must be finite and in [0, 1]");
    }

    if (speech_probability >= config_.speech_threshold) {
        active_duration_ = saturating_add(active_duration_, window_duration);
        silence_duration_ = std::chrono::milliseconds{0};
        if (active_duration_ >= config_.minimum_speech_duration) {
            is_speech_ = true;
        }
    } else {
        active_duration_ = std::chrono::milliseconds{0};
        silence_duration_ = saturating_add(silence_duration_, window_duration);
        if (silence_duration_ >= config_.minimum_silence_duration) {
            is_speech_ = false;
        }
    }
    return is_speech_;
}

void SpeechSegmenter::reset() noexcept {
    active_duration_ = std::chrono::milliseconds{0};
    silence_duration_ = std::chrono::milliseconds{0};
    is_speech_ = false;
}

bool SpeechSegmenter::is_speech() const noexcept {
    return is_speech_;
}

StreamingDetector::StreamingDetector(Config config) : segmenter_(config) {}

StreamingDetector::StreamingDetector(
    const std::filesystem::path& model_file, Config config)
    : detector_(model_file), segmenter_(config) {}

void StreamingDetector::set_config(Config config) {
    segmenter_ = SpeechSegmenter(config);
    reset();
}

std::vector<WindowResult> StreamingDetector::push(
    std::span<const float> mono_16khz_samples) {
    validate_samples(mono_16khz_samples);
    if (mono_16khz_samples.size() >
        std::numeric_limits<std::uint64_t>::max() - samples_seen_) {
        throw std::overflow_error("PulseVAD stream sample counter overflow");
    }
    if (mono_16khz_samples.size() >
        std::numeric_limits<std::size_t>::max() - buffered_samples_) {
        throw std::overflow_error("PulseVAD stream buffer size overflow");
    }

    std::vector<WindowResult> results;
    const std::size_t full_windows =
        (buffered_samples_ + mono_16khz_samples.size()) / window_samples;
    results.reserve(full_windows);

    for (const float sample : mono_16khz_samples) {
        window_[buffered_samples_++] = sample;
        ++samples_seen_;
        if (buffered_samples_ == window_samples) {
            const float probability = detector_.probability(window_);
            const bool is_speech = segmenter_.push(probability);
            results.push_back(WindowResult{
                samples_seen_ - window_samples,
                samples_seen_,
                probability,
                is_speech,
            });
            buffered_samples_ = 0;
        }
    }
    return results;
}

void StreamingDetector::reset() noexcept {
    window_.fill(0.0F);
    buffered_samples_ = 0;
    samples_seen_ = 0;
    segmenter_.reset();
}

std::uint64_t StreamingDetector::samples_seen() const noexcept {
    return samples_seen_;
}

std::size_t StreamingDetector::buffered_samples() const noexcept {
    return buffered_samples_;
}

}  // namespace pulsevad
