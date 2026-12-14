#pragma once

#include <pulsevad/pulsevad.hpp>

#include <array>
#include "model.hpp"

namespace pulsevad::detail {

inline constexpr int feature_bins = 64;
inline constexpr int feature_frames = 21;
inline constexpr int feature_count = feature_bins * feature_frames;

using Features = std::array<float, feature_count>;

void extract_features(const float* audio, Features& output, const ModelData& model);

}  // namespace pulsevad::detail
