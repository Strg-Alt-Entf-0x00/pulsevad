#pragma once

#include <filesystem>
#include <vector>

namespace pulsevad::examples {

[[nodiscard]] std::vector<float> read_pcm16_mono_16khz_wav(
    const std::filesystem::path& path);

}  // namespace pulsevad::examples
