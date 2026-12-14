#include "inference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace pulsevad::detail {
namespace {

constexpr std::size_t frame_count = 21;
constexpr std::size_t max_channels = 128;
constexpr std::size_t max_feature_values = max_channels * frame_count;
constexpr std::size_t residual_values = 64 * frame_count;

using Buffer = std::array<float, max_feature_values>;
using ResidualBuffer = std::array<float, residual_values>;

struct Workspace {
    Buffer first{};
    Buffer second{};
    ResidualBuffer residual{};
    ResidualBuffer main_branch{};
};

void pointwise(
    std::span<const float> input,
    std::size_t input_channels,
    std::size_t output_channels,
    std::span<const float> weights,
    std::span<const float> biases,
    bool relu,
    std::span<float> output) {
    for (std::size_t out_channel = 0; out_channel < output_channels; ++out_channel) {
        const std::size_t output_offset = out_channel * frame_count;
        const std::size_t weight_offset = out_channel * input_channels;
        const float bias = biases.empty() ? 0.0F : biases[out_channel];
        for (std::size_t frame = 0; frame < frame_count; ++frame) {
            float value = bias;
            for (std::size_t in_channel = 0; in_channel < input_channels; ++in_channel) {
                value += input[in_channel * frame_count + frame] *
                         weights[weight_offset + in_channel];
            }
            output[output_offset + frame] =
                relu ? std::max(value, 0.0F) : value;
        }
    }
}

void depthwise(
    std::span<const float> input,
    std::size_t channels,
    std::size_t kernel_size,
    int padding,
    int dilation,
    std::span<const float> weights,
    std::span<float> output) {
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const std::size_t channel_offset = channel * frame_count;
        const std::size_t weight_offset = channel * kernel_size;
        for (int frame = 0; frame < static_cast<int>(frame_count); ++frame) {
            float value = 0.0F;
            for (std::size_t kernel = 0; kernel < kernel_size; ++kernel) {
                const int input_frame =
                    frame - padding + static_cast<int>(kernel) * dilation;
                if (input_frame >= 0 &&
                    input_frame < static_cast<int>(frame_count)) {
                    value += input[channel_offset + static_cast<std::size_t>(input_frame)] *
                             weights[weight_offset + kernel];
                }
            }
            output[channel_offset + static_cast<std::size_t>(frame)] = value;
        }
    }
}

}  // namespace

float infer_probability(const Features& features, const ModelData& model) {
    Workspace workspace;

    pointwise(features, 64, 12, model.layers[0].weights, model.layers[0].biases,
              true, workspace.first);
    depthwise(workspace.first, 12, 11, 5, 1, model.layers[1].weights,
              workspace.second);
    pointwise(workspace.second, 12, 8, model.layers[2].weights,
              model.layers[2].biases, true, workspace.first);
    pointwise(workspace.first, 8, 8, model.layers[3].weights, model.layers[3].biases,
              true, workspace.second);
    pointwise(workspace.second, 8, 8, model.layers[4].weights, model.layers[4].biases,
              true, workspace.residual);

    depthwise(workspace.residual, 8, 17, 8, 1, model.layers[5].weights,
              workspace.first);
    pointwise(workspace.first, 8, 8, model.layers[6].weights,
              model.layers[6].biases, true, workspace.second);
    depthwise(workspace.second, 8, 17, 8, 1, model.layers[7].weights,
              workspace.first);
    pointwise(workspace.first, 8, 8, model.layers[8].weights,
              model.layers[8].biases, false, workspace.main_branch);
    pointwise(workspace.residual, 8, 8, model.layers[9].weights, model.layers[9].biases,
              false, workspace.second);

    for (std::size_t i = 0; i < 8 * frame_count; ++i) {
        workspace.first[i] =
            std::max(workspace.main_branch[i] + workspace.second[i], 0.0F);
    }

    depthwise(workspace.first, 8, 29, 28, 2, model.layers[10].weights,
              workspace.second);
    pointwise(workspace.second, 8, 8, model.layers[11].weights,
              model.layers[11].biases, true, workspace.first);
    pointwise(workspace.first, 8, 8, model.layers[12].weights, model.layers[12].biases,
              true, workspace.second);

    std::array<float, 8> pooled{};
    for (std::size_t channel = 0; channel < pooled.size(); ++channel) {
        float sum = 0.0F;
        for (std::size_t frame = 0; frame < frame_count; ++frame) {
            sum += workspace.second[channel * frame_count + frame];
        }
        pooled[channel] = sum / static_cast<float>(frame_count);
    }

    float non_speech_logit = model.layers[13].biases[0];
    float speech_logit = model.layers[13].biases[1];
    for (std::size_t channel = 0; channel < pooled.size(); ++channel) {
        non_speech_logit += pooled[channel] * model.layers[13].weights[channel];
        speech_logit += pooled[channel] *
                        model.layers[13].weights[pooled.size() + channel];
    }

    const float logit_difference = speech_logit - non_speech_logit;
    if (logit_difference >= 0.0F) {
        return 1.0F / (1.0F + std::exp(-logit_difference));
    }
    const float exponential = std::exp(logit_difference);
    return exponential / (1.0F + exponential);
}

}  // namespace pulsevad::detail
