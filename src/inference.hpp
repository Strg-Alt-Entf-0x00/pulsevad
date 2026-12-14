#pragma once

#include "frontend.hpp"
#include "model.hpp"

namespace pulsevad::detail {

[[nodiscard]] float infer_probability(const Features& features, const ModelData& model);

}  // namespace pulsevad::detail
