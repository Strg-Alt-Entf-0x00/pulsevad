#pragma once

#include "frontend.hpp"

namespace pulsevad::detail {

[[nodiscard]] float infer_probability(const Features& features);

}  // namespace pulsevad::detail
