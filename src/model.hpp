#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace pulsevad::detail {

struct MelBin {
    std::uint16_t start;
    std::uint16_t count;
    std::uint16_t offset;
};

struct LayerWeights {
    std::vector<float> weights;
    std::vector<float> biases;
};

struct ModelData {
    std::vector<float> mel_weights;
    std::array<MelBin, 64> mel_bins{};
    std::array<LayerWeights, 14> layers;
    std::string checkpoint_sha256;
    std::string filterbank_sha256;
};

[[nodiscard]] std::shared_ptr<const ModelData> embedded_model();
[[nodiscard]] std::shared_ptr<const ModelData> load_model_file(
    const std::filesystem::path& path);
void write_model_file(const std::filesystem::path& path, const ModelData& model);
[[nodiscard]] std::vector<float> decode_mel_filterbank(
    const std::vector<std::uint8_t>& bytes);
[[nodiscard]] std::string sha256_hex(const std::vector<std::uint8_t>& bytes);

}  // namespace pulsevad::detail
