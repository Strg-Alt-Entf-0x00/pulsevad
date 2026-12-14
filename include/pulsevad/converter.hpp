#pragma once

#include <filesystem>

namespace pulsevad {

struct ModelConversionOptions {
    std::filesystem::path safetensors_file;
    std::filesystem::path mel_filterbank_npy;
    std::filesystem::path output_header;
};

struct RuntimeModelConversionOptions {
    std::filesystem::path pytorch_checkpoint_file;
    std::filesystem::path mel_filterbank_npy;
    std::filesystem::path output_model_file;
};

// Converts the pinned upstream .pth checkpoint without loading or executing
// Python pickle objects. The output is a versioned model file loadable by Detector.
void convert_official_model(const RuntimeModelConversionOptions& options);

// Generates the compile-time model_data.hpp from Safetensors and a non-pickled
// NumPy filterbank. This is intended for library maintainers, not host apps.
void convert_model(const ModelConversionOptions& options);

}  // namespace pulsevad
