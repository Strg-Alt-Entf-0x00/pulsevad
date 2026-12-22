#include "inference.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace pulsevad::detail {
namespace {

constexpr std::size_t frame_count = 21;
constexpr std::size_t max_channels = 12;
constexpr std::size_t residual_channels = 8;
constexpr std::size_t max_feature_values = max_channels * frame_count;
constexpr std::size_t residual_values = residual_channels * frame_count;

using Buffer = std::array<float, max_feature_values>;
using ResidualBuffer = std::array<float, residual_values>;

struct Workspace {
    alignas(16) Buffer first;
    alignas(16) Buffer second;
    alignas(16) ResidualBuffer residual;
    alignas(16) ResidualBuffer main_branch;
};

void pointwise(
    std::span<const float> input,
    std::size_t input_channels,
    std::size_t output_channels,
    std::span<const float> weights,
    std::span<const float> biases,
    bool relu,
    std::span<float> output) noexcept {
    for (std::size_t out_channel = 0; out_channel < output_channels; ++out_channel) {
        const std::size_t output_offset = out_channel * frame_count;
        const std::size_t weight_offset = out_channel * input_channels;
        const float bias = biases.empty() ? 0.0F : biases[out_channel];
        using simd::F32x4;
        using simd::load_f32x4;
        using simd::max;
        using simd::mul_add;
        using simd::splat_f32x4;
        using simd::store_f32x4;
        F32x4 acc0 = splat_f32x4(bias);
        F32x4 acc1 = acc0;
        F32x4 acc2 = acc0;
        F32x4 acc3 = acc0;
        F32x4 acc4 = acc0;
        float acc5 = bias;
        for (std::size_t in_channel = 0; in_channel < input_channels; ++in_channel) {
            const float weight = weights[weight_offset + in_channel];
            const F32x4 wv = splat_f32x4(weight);
            const float* row = input.data() + in_channel * frame_count;
            acc0 = mul_add(load_f32x4(row), wv, acc0);
            acc1 = mul_add(load_f32x4(row + 4), wv, acc1);
            acc2 = mul_add(load_f32x4(row + 8), wv, acc2);
            acc3 = mul_add(load_f32x4(row + 12), wv, acc3);
            acc4 = mul_add(load_f32x4(row + 16), wv, acc4);
            acc5 += row[20] * weight;
        }
        float* out_row = output.data() + output_offset;
        if (relu) {
            const F32x4 zero = splat_f32x4(0.0F);
            store_f32x4(out_row, max(acc0, zero));
            store_f32x4(out_row + 4, max(acc1, zero));
            store_f32x4(out_row + 8, max(acc2, zero));
            store_f32x4(out_row + 12, max(acc3, zero));
            store_f32x4(out_row + 16, max(acc4, zero));
            out_row[20] = std::max(acc5, 0.0F);
        } else {
            store_f32x4(out_row, acc0);
            store_f32x4(out_row + 4, acc1);
            store_f32x4(out_row + 8, acc2);
            store_f32x4(out_row + 12, acc3);
            store_f32x4(out_row + 16, acc4);
            out_row[20] = acc5;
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
    std::span<float> output) noexcept {
    constexpr int frames = static_cast<int>(frame_count);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const std::size_t channel_offset = channel * frame_count;
        const std::size_t weight_offset = channel * kernel_size;
        const float* in_row = input.data() + channel_offset;
        std::array<float, frame_count> accumulator{};
        for (std::size_t kernel = 0; kernel < kernel_size; ++kernel) {
            const int shift = static_cast<int>(kernel) * dilation - padding;
            const int frame_begin = std::max(0, -shift);
            const int frame_end = std::min(frames, frames - shift);
            const float weight = weights[weight_offset + kernel];
            for (int frame = frame_begin; frame < frame_end; ++frame) {
                accumulator[static_cast<std::size_t>(frame)] +=
                    in_row[frame + shift] * weight;
            }
        }
        float* out_row = output.data() + channel_offset;
        for (std::size_t frame = 0; frame < frame_count; ++frame) {
            out_row[frame] = accumulator[frame];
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
