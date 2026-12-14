#include "model.hpp"

#include "model_data.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace pulsevad::detail {
namespace {

struct LayerSpec {
    std::string_view weight_name;
    std::string_view bias_name;
    std::size_t weight_count;
    std::size_t bias_count;
};

constexpr std::array<LayerSpec, 14> layer_specs{{
    {"adapter.weight", "adapter.bias", 768, 12},
    {"conv0_dw.weight", "", 132, 0},
    {"conv0_pw.weight", "conv0_pw.bias", 96, 8},
    {"block1.weight", "block1.bias", 64, 8},
    {"block2.weight", "block2.bias", 64, 8},
    {"subA_dw.weight", "", 136, 0},
    {"subA_pw.weight", "subA_pw.bias", 64, 8},
    {"subC_dw.weight", "", 136, 0},
    {"subC_pw.weight", "subC_pw.bias", 64, 8},
    {"skip.weight", "skip.bias", 64, 8},
    {"conv4_dw.weight", "", 232, 0},
    {"conv4_pw.weight", "conv4_pw.bias", 64, 8},
    {"conv5.weight", "conv5.bias", 64, 8},
    {"classifier.weight", "classifier.bias", 16, 2},
}};

constexpr std::size_t parameter_count = [] {
    std::size_t result = 0;
    for (const LayerSpec& layer : layer_specs) {
        result += layer.weight_count + layer.bias_count;
    }
    return result;
}();

constexpr std::array<std::uint8_t, 8> file_magic{{
    'P', 'V', 'A', 'D', 'M', 'O', 'D', '1',
}};
constexpr std::uint32_t file_version = 1;
constexpr std::uint32_t mel_weight_count = 500;
constexpr std::uint32_t mel_bin_count = 64;

std::atomic<std::uint64_t> temporary_file_counter{0};

std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc = 0xffffffffU;
    for (std::size_t index = 0; index < size; ++index) {
        crc ^= data[index];
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xedb88320U & mask);
        }
    }
    return ~crc;
}

void append_u16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xffU));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8U));
}

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
}

std::uint16_t read_u16(const std::vector<std::uint8_t>& bytes, std::size_t& offset) {
    if (offset > bytes.size() || bytes.size() - offset < 2U) {
        throw std::runtime_error("PulseVAD model file is truncated");
    }
    const std::uint16_t value = static_cast<std::uint16_t>(bytes[offset]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[offset + 1U]) << 8U);
    offset += 2U;
    return value;
}

std::uint32_t read_u32(const std::vector<std::uint8_t>& bytes, std::size_t& offset) {
    if (offset > bytes.size() || bytes.size() - offset < 4U) {
        throw std::runtime_error("PulseVAD model file is truncated");
    }
    std::uint32_t value = 0;
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        value |= static_cast<std::uint32_t>(bytes[offset++]) << shift;
    }
    return value;
}

void append_float(std::vector<std::uint8_t>& bytes, float value) {
    append_u32(bytes, std::bit_cast<std::uint32_t>(value));
}

float read_float(const std::vector<std::uint8_t>& bytes, std::size_t& offset) {
    return std::bit_cast<float>(read_u32(bytes, offset));
}

void validate_digest(std::string_view digest, std::string_view field) {
    if (digest.size() != 64U ||
        !std::all_of(digest.begin(), digest.end(), [](char value) {
            return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
        })) {
        throw std::runtime_error("PulseVAD model has invalid " + std::string(field) + " metadata");
    }
}

void validate_model(const ModelData& model) {
    if (model.mel_weights.size() != mel_weight_count) {
        throw std::runtime_error("PulseVAD model must contain exactly 500 sparse Mel weights");
    }
    validate_digest(model.checkpoint_sha256, "checkpoint SHA-256");
    validate_digest(model.filterbank_sha256, "filterbank SHA-256");
    for (float value : model.mel_weights) {
        if (!std::isfinite(value) || value < 0.0F) {
            throw std::runtime_error("PulseVAD Mel weights must be finite and non-negative");
        }
    }
    std::size_t expected_offset = 0;
    for (const MelBin& bin : model.mel_bins) {
        if (expected_offset > mel_weight_count || bin.start > 257U ||
            bin.count > 257U - bin.start ||
            bin.offset != expected_offset || bin.count > mel_weight_count - expected_offset) {
            throw std::runtime_error("PulseVAD Mel-bin table is malformed");
        }
        expected_offset += bin.count;
    }
    if (expected_offset != mel_weight_count) {
        throw std::runtime_error("PulseVAD Mel-bin table does not cover all sparse weights");
    }
    for (std::size_t index = 0; index < layer_specs.size(); ++index) {
        const LayerWeights& layer = model.layers[index];
        const LayerSpec& spec = layer_specs[index];
        if (layer.weights.size() != spec.weight_count ||
            layer.biases.size() != spec.bias_count) {
            throw std::runtime_error("PulseVAD tensor manifest is incomplete");
        }
        for (float value : layer.weights) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("PulseVAD model weights must be finite");
            }
        }
        for (float value : layer.biases) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("PulseVAD model biases must be finite");
            }
        }
    }
}

std::vector<std::uint8_t> serialize_model(const ModelData& model) {
    validate_model(model);
    std::vector<std::uint8_t> bytes;
    const std::size_t float_count = mel_weight_count + parameter_count;
    bytes.reserve(8U + 16U + 128U + float_count * sizeof(float) +
                  mel_bin_count * 6U + 4U);
    bytes.insert(bytes.end(), file_magic.begin(), file_magic.end());
    append_u32(bytes, file_version);
    append_u32(bytes, static_cast<std::uint32_t>(parameter_count));
    append_u32(bytes, mel_weight_count);
    append_u32(bytes, mel_bin_count);
    bytes.insert(bytes.end(), model.checkpoint_sha256.begin(), model.checkpoint_sha256.end());
    bytes.insert(bytes.end(), model.filterbank_sha256.begin(), model.filterbank_sha256.end());
    for (float value : model.mel_weights) append_float(bytes, value);
    for (const MelBin& bin : model.mel_bins) {
        append_u16(bytes, bin.start);
        append_u16(bytes, bin.count);
        append_u16(bytes, bin.offset);
    }
    for (const LayerWeights& layer : model.layers) {
        for (float value : layer.weights) append_float(bytes, value);
        for (float value : layer.biases) append_float(bytes, value);
    }
    append_u32(bytes, crc32(bytes.data(), bytes.size()));
    return bytes;
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot open PulseVAD model file: " + path.string());
    }
    const std::streamoff size = input.tellg();
    constexpr std::size_t expected_size =
        8U + 16U + 128U + (mel_weight_count + parameter_count) * sizeof(float) +
        mel_bin_count * 6U + 4U;
    if (size != static_cast<std::streamoff>(expected_size)) {
        throw std::runtime_error("PulseVAD model file has an invalid size");
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(expected_size);
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("failed reading PulseVAD model file");
    }
    return bytes;
}

}  // namespace

std::shared_ptr<const ModelData> embedded_model() {
    static const std::shared_ptr<const ModelData> model = [] {
        auto result = std::make_shared<ModelData>();
        result->mel_weights.assign(model::mel_weights.begin(), model::mel_weights.end());
        for (std::size_t index = 0; index < result->mel_bins.size(); ++index) {
            const model::MelBin& source = model::mel_bins[index];
            result->mel_bins[index] = {source.start, source.count, source.offset};
        }
        result->layers[0].weights.assign(model::adapter_weights.begin(), model::adapter_weights.end());
        result->layers[0].biases.assign(model::adapter_bias.begin(), model::adapter_bias.end());
        result->layers[1].weights.assign(model::conv0_dw_weights.begin(), model::conv0_dw_weights.end());
        result->layers[2].weights.assign(model::conv0_pw_weights.begin(), model::conv0_pw_weights.end());
        result->layers[2].biases.assign(model::conv0_pw_bias.begin(), model::conv0_pw_bias.end());
        result->layers[3].weights.assign(model::block1_weights.begin(), model::block1_weights.end());
        result->layers[3].biases.assign(model::block1_bias.begin(), model::block1_bias.end());
        result->layers[4].weights.assign(model::block2_weights.begin(), model::block2_weights.end());
        result->layers[4].biases.assign(model::block2_bias.begin(), model::block2_bias.end());
        result->layers[5].weights.assign(model::sub_a_dw_weights.begin(), model::sub_a_dw_weights.end());
        result->layers[6].weights.assign(model::sub_a_pw_weights.begin(), model::sub_a_pw_weights.end());
        result->layers[6].biases.assign(model::sub_a_pw_bias.begin(), model::sub_a_pw_bias.end());
        result->layers[7].weights.assign(model::sub_c_dw_weights.begin(), model::sub_c_dw_weights.end());
        result->layers[8].weights.assign(model::sub_c_pw_weights.begin(), model::sub_c_pw_weights.end());
        result->layers[8].biases.assign(model::sub_c_pw_bias.begin(), model::sub_c_pw_bias.end());
        result->layers[9].weights.assign(model::skip_weights.begin(), model::skip_weights.end());
        result->layers[9].biases.assign(model::skip_bias.begin(), model::skip_bias.end());
        result->layers[10].weights.assign(model::conv4_dw_weights.begin(), model::conv4_dw_weights.end());
        result->layers[11].weights.assign(model::conv4_pw_weights.begin(), model::conv4_pw_weights.end());
        result->layers[11].biases.assign(model::conv4_pw_bias.begin(), model::conv4_pw_bias.end());
        result->layers[12].weights.assign(model::conv5_weights.begin(), model::conv5_weights.end());
        result->layers[12].biases.assign(model::conv5_bias.begin(), model::conv5_bias.end());
        result->layers[13].weights.assign(model::classifier_weights.begin(), model::classifier_weights.end());
        result->layers[13].biases.assign(model::classifier_bias.begin(), model::classifier_bias.end());
        result->checkpoint_sha256 =
            "37f3ff5db87e6e2f2beec9a31e05e7b0d7b7b48030d7c93365d094e661a6f4b6";
        result->filterbank_sha256 =
            "6db831a2412a81992e6a67e2aa4a0a256722decd1ee09cb39bd933de8cbd34ab";
        validate_model(*result);
        return std::shared_ptr<const ModelData>(std::move(result));
    }();
    return model;
}

std::shared_ptr<const ModelData> load_model_file(const std::filesystem::path& path) {
    const std::vector<std::uint8_t> bytes = read_file(path);
    if (!std::equal(file_magic.begin(), file_magic.end(), bytes.begin())) {
        throw std::runtime_error("invalid PulseVAD model magic");
    }
    const std::uint32_t stored_crc = [&bytes] {
        std::size_t offset = bytes.size() - 4U;
        return read_u32(bytes, offset);
    }();
    if (crc32(bytes.data(), bytes.size() - 4U) != stored_crc) {
        throw std::runtime_error("PulseVAD model checksum mismatch");
    }
    std::size_t offset = file_magic.size();
    if (read_u32(bytes, offset) != file_version ||
        read_u32(bytes, offset) != parameter_count ||
        read_u32(bytes, offset) != mel_weight_count ||
        read_u32(bytes, offset) != mel_bin_count) {
        throw std::runtime_error("unsupported PulseVAD model version or tensor manifest");
    }
    auto model = std::make_shared<ModelData>();
    model->checkpoint_sha256.assign(
        reinterpret_cast<const char*>(bytes.data() + offset), 64U);
    offset += 64U;
    model->filterbank_sha256.assign(
        reinterpret_cast<const char*>(bytes.data() + offset), 64U);
    offset += 64U;
    model->mel_weights.resize(mel_weight_count);
    for (float& value : model->mel_weights) value = read_float(bytes, offset);
    for (MelBin& bin : model->mel_bins) {
        bin.start = read_u16(bytes, offset);
        bin.count = read_u16(bytes, offset);
        bin.offset = read_u16(bytes, offset);
    }
    for (std::size_t index = 0; index < layer_specs.size(); ++index) {
        LayerWeights& layer = model->layers[index];
        layer.weights.resize(layer_specs[index].weight_count);
        layer.biases.resize(layer_specs[index].bias_count);
        for (float& value : layer.weights) value = read_float(bytes, offset);
        for (float& value : layer.biases) value = read_float(bytes, offset);
    }
    if (offset + 4U != bytes.size()) {
        throw std::runtime_error("PulseVAD model payload has unexpected trailing data");
    }
    validate_model(*model);
    return model;
}

void write_model_file(const std::filesystem::path& path, const ModelData& model) {
    if (path.empty()) {
        throw std::runtime_error("PulseVAD model output path is required");
    }
    const std::filesystem::path output = std::filesystem::absolute(path).lexically_normal();
    if (std::filesystem::exists(output)) {
        throw std::runtime_error("PulseVAD model output already exists: " + output.string());
    }
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
    const std::vector<std::uint8_t> bytes = serialize_model(model);
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temporary = output.parent_path() /
        (output.filename().string() + ".staging-" + std::to_string(nonce) + "-" +
         std::to_string(temporary_file_counter.fetch_add(1)));
    try {
        {
            std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
            if (!file) {
                throw std::runtime_error("cannot create staged PulseVAD model file");
            }
            file.write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
            file.close();
            if (!file) {
                throw std::runtime_error("failed writing staged PulseVAD model file");
            }
        }
        static_cast<void>(load_model_file(temporary));
        std::error_code error;
        std::filesystem::create_hard_link(temporary, output, error);
        if (error) {
            throw std::runtime_error("cannot publish PulseVAD model without overwriting: " +
                                     error.message());
        }
        std::filesystem::remove(temporary, error);
        if (error) {
            std::error_code rollback_error;
            std::filesystem::remove(output, rollback_error);
            throw std::runtime_error("cannot remove staged PulseVAD model: " + error.message());
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

}  // namespace pulsevad::detail
