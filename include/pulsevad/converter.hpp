#pragma once

#include <filesystem>

namespace pulsevad {

struct ModelConversionOptions {
    std::filesystem::path safetensors_file;
    std::filesystem::path mel_filterbank_npy;
    std::filesystem::path output_header;
};

// Generates the compile-time model_data.hpp from Safetensors and a non-pickled
// NumPy filterbank. This is intended for library maintainers, not host apps.
void convert_model(const ModelConversionOptions& options);

}  // namespace pulsevad
