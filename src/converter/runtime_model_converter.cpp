#include <pulsevad/converter.hpp>

#include "model.hpp"
#include "pytorch_checkpoint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pulsevad {
namespace {

struct LayerSpec {
    std::string_view weight_key;
    std::string_view bias_key;
    std::vector<std::size_t> weight_shape;
};

const std::array<LayerSpec, 14> layer_specs{{
    {"adapter.weight", "adapter.bias", {12, 64, 1}},
    {"conv0_dw.weight", "", {12, 1, 11}},
    {"conv0_pw.weight", "conv0_pw.bias", {8, 12, 1}},
    {"block1.weight", "block1.bias", {8, 8, 1}},
    {"block2.weight", "block2.bias", {8, 8, 1}},
    {"subA_dw.weight", "", {8, 1, 17}},
    {"subA_pw.weight", "subA_pw.bias", {8, 8, 1}},
    {"subC_dw.weight", "", {8, 1, 17}},
    {"subC_pw.weight", "subC_pw.bias", {8, 8, 1}},
    {"skip.weight", "skip.bias", {8, 8, 1}},
    {"conv4_dw.weight", "", {8, 1, 29}},
    {"conv4_pw.weight", "conv4_pw.bias", {8, 8, 1}},
    {"conv5.weight", "conv5.bias", {8, 8, 1}},
    {"classifier.weight", "classifier.bias", {2, 8}},
}};

constexpr std::string_view official_checkpoint_sha256 =
    "37f3ff5db87e6e2f2beec9a31e05e7b0d7b7b48030d7c93365d094e661a6f4b6";
constexpr std::string_view official_filterbank_sha256 =
    "6db831a2412a81992e6a67e2aa4a0a256722decd1ee09cb39bd933de8cbd34ab";

std::vector<float> sparse_filterbank(
    const std::vector<float>& filterbank,
    std::array<detail::MelBin, 64>& bins) {
    if (filterbank.size() != 257U * 64U) {
        throw std::runtime_error("Expected the pinned (257, 64) PulseVAD Mel filterbank");
    }
    std::vector<float> weights;
    weights.reserve(500);
    for (std::size_t mel = 0; mel < bins.size(); ++mel) {
        std::size_t first = 257;
        std::size_t last = 0;
        for (std::size_t row = 0; row < 257; ++row) {
            const float value = filterbank[row * 64U + mel];
            if (!std::isfinite(value) || value < 0.0F) {
                throw std::runtime_error("Mel filterbank values must be finite and non-negative");
            }
            if (value != 0.0F) {
                first = std::min(first, row);
                last = row;
            }
        }
        if (first == 257U) {
            throw std::runtime_error("PulseVAD Mel filters must not be empty");
        }
        const std::size_t offset = weights.size();
        for (std::size_t row = first; row <= last; ++row) {
            const float value = filterbank[row * 64U + mel];
            if (value == 0.0F) {
                throw std::runtime_error("Mel filterbank contains a non-contiguous filter");
            }
            weights.push_back(value);
        }
        if (first > std::numeric_limits<std::uint16_t>::max() ||
            last - first + 1U > std::numeric_limits<std::uint16_t>::max() ||
            offset > std::numeric_limits<std::uint16_t>::max()) {
            throw std::runtime_error("Mel filterbank dimensions exceed model format limits");
        }
        bins[mel] = {
            static_cast<std::uint16_t>(first),
            static_cast<std::uint16_t>(last - first + 1U),
            static_cast<std::uint16_t>(offset),
        };
    }
    if (weights.size() != 500U) {
        throw std::runtime_error("Pinned PulseVAD filterbank must contain 500 sparse weights");
    }
    return weights;
}

detail::ModelData load_official_checkpoint(
    const std::filesystem::path& checkpoint,
    const std::filesystem::path& filterbank_path) {
    const std::vector<std::uint8_t> checkpoint_bytes =
        safe_torch_checkpoint::read_file(checkpoint);
    const std::vector<std::uint8_t> filterbank_bytes =
        safe_torch_checkpoint::read_file(filterbank_path);
    const std::string checkpoint_hash = detail::sha256_hex(checkpoint_bytes);
    const std::string filterbank_hash = detail::sha256_hex(filterbank_bytes);
    if (checkpoint_hash != official_checkpoint_sha256) {
        throw std::runtime_error(
            "Unsupported PulseVAD checkpoint revision: SHA-256 does not match pinned upstream v0.1.3");
    }
    if (filterbank_hash != official_filterbank_sha256) {
        throw std::runtime_error(
            "Unsupported PulseVAD filterbank revision: SHA-256 does not match pinned upstream v0.1.3");
    }

    const auto tensors = safe_torch_checkpoint::read_state_dict(checkpoint, "state_dict");
    std::size_t expected_tensor_count = 0;
    for (const LayerSpec& layer : layer_specs) {
        ++expected_tensor_count;
        if (!layer.bias_key.empty()) ++expected_tensor_count;
    }
    if (tensors.size() != expected_tensor_count) {
        throw std::runtime_error("PulseVAD checkpoint tensor count does not match its exact model manifest");
    }

    detail::ModelData model;
    model.checkpoint_sha256 = checkpoint_hash;
    model.filterbank_sha256 = filterbank_hash;
    const std::vector<float> dense_filterbank =
        detail::decode_mel_filterbank(filterbank_bytes);
    model.mel_weights = sparse_filterbank(dense_filterbank, model.mel_bins);

    for (std::size_t index = 0; index < layer_specs.size(); ++index) {
        const LayerSpec& spec = layer_specs[index];
        const auto weights = tensors.find(std::string(spec.weight_key));
        if (weights == tensors.end() || weights->second.shape != spec.weight_shape) {
            throw std::runtime_error(
                "Missing or malformed PulseVAD tensor: " + std::string(spec.weight_key));
        }
        model.layers[index].weights = weights->second.values;
        if (!spec.bias_key.empty()) {
            const auto bias = tensors.find(std::string(spec.bias_key));
            const std::vector<std::size_t> expected_bias_shape{spec.weight_shape.front()};
            if (bias == tensors.end() || bias->second.shape != expected_bias_shape) {
                throw std::runtime_error(
                    "Missing or malformed PulseVAD tensor: " + std::string(spec.bias_key));
            }
            model.layers[index].biases = bias->second.values;
        }
    }
    return model;
}

}  // namespace

void convert_official_model(const RuntimeModelConversionOptions& options) {
    if (options.pytorch_checkpoint_file.empty() || options.mel_filterbank_npy.empty() ||
        options.output_model_file.empty()) {
        throw std::invalid_argument("PulseVAD checkpoint, filterbank, and model output paths are required");
    }
    if (options.pytorch_checkpoint_file.extension() != ".pth") {
        throw std::invalid_argument("PulseVAD accepts only the pinned official .pth checkpoint");
    }
    if (options.output_model_file.extension() != ".pulsevad") {
        throw std::invalid_argument("PulseVAD runtime model output must use the .pulsevad extension");
    }
    detail::ModelData model = load_official_checkpoint(
        options.pytorch_checkpoint_file, options.mel_filterbank_npy);
    detail::write_model_file(options.output_model_file, model);
}

}  // namespace pulsevad
