#pragma once

#include <algorithm>

#if defined(_M_ARM64) || defined(__aarch64__)
#define PULSEVAD_SIMD_NEON 1
#define PULSEVAD_SIMD_SSE2 0
#include <arm_neon.h>
#elif defined(_M_X64) || defined(__x86_64__) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
#define PULSEVAD_SIMD_NEON 0
#define PULSEVAD_SIMD_SSE2 1
#include <emmintrin.h>
#else
#define PULSEVAD_SIMD_NEON 0
#define PULSEVAD_SIMD_SSE2 0
#endif

namespace pulsevad::detail::simd {

#if PULSEVAD_SIMD_NEON

struct F64x2 {
    float64x2_t value;
};

[[nodiscard]] inline F64x2 load_f64x2(const double* ptr) noexcept {
    return {vld1q_f64(ptr)};
}
inline void store_f64x2(double* ptr, F64x2 v) noexcept {
    vst1q_f64(ptr, v.value);
}
[[nodiscard]] inline F64x2 splat_f64x2(double scalar) noexcept {
    return {vdupq_n_f64(scalar)};
}
[[nodiscard]] inline F64x2 add(F64x2 a, F64x2 b) noexcept {
    return {vaddq_f64(a.value, b.value)};
}
[[nodiscard]] inline F64x2 sub(F64x2 a, F64x2 b) noexcept {
    return {vsubq_f64(a.value, b.value)};
}
[[nodiscard]] inline F64x2 mul(F64x2 a, F64x2 b) noexcept {
    return {vmulq_f64(a.value, b.value)};
}
[[nodiscard]] inline F64x2 mul_add(F64x2 a, F64x2 b, F64x2 c) noexcept {
    return {vfmaq_f64(c.value, a.value, b.value)};
}
[[nodiscard]] inline F64x2 neg_mul_add(F64x2 a, F64x2 b, F64x2 c) noexcept {
    return {vfmsq_f64(c.value, a.value, b.value)};
}
[[nodiscard]] inline F64x2 swap_lanes(F64x2 v) noexcept {
    return {vextq_f64(v.value, v.value, 1)};
}

struct F32x4 {
    float32x4_t value;
};

[[nodiscard]] inline F32x4 load_f32x4(const float* ptr) noexcept {
    return {vld1q_f32(ptr)};
}
inline void store_f32x4(float* ptr, F32x4 v) noexcept {
    vst1q_f32(ptr, v.value);
}
[[nodiscard]] inline F32x4 splat_f32x4(float scalar) noexcept {
    return {vdupq_n_f32(scalar)};
}
[[nodiscard]] inline F32x4 mul_add(F32x4 a, F32x4 b, F32x4 c) noexcept {
    return {vfmaq_f32(c.value, a.value, b.value)};
}
[[nodiscard]] inline F32x4 max(F32x4 a, F32x4 b) noexcept {
    return {vmaxq_f32(a.value, b.value)};
}

#elif PULSEVAD_SIMD_SSE2

struct F64x2 {
    __m128d value;
};

[[nodiscard]] inline F64x2 load_f64x2(const double* ptr) noexcept {
    return {_mm_loadu_pd(ptr)};
}
inline void store_f64x2(double* ptr, F64x2 v) noexcept {
    _mm_storeu_pd(ptr, v.value);
}
[[nodiscard]] inline F64x2 splat_f64x2(double scalar) noexcept {
    return {_mm_set1_pd(scalar)};
}
[[nodiscard]] inline F64x2 add(F64x2 a, F64x2 b) noexcept {
    return {_mm_add_pd(a.value, b.value)};
}
[[nodiscard]] inline F64x2 sub(F64x2 a, F64x2 b) noexcept {
    return {_mm_sub_pd(a.value, b.value)};
}
[[nodiscard]] inline F64x2 mul(F64x2 a, F64x2 b) noexcept {
    return {_mm_mul_pd(a.value, b.value)};
}
[[nodiscard]] inline F64x2 mul_add(F64x2 a, F64x2 b, F64x2 c) noexcept {
    return {_mm_add_pd(c.value, _mm_mul_pd(a.value, b.value))};
}
[[nodiscard]] inline F64x2 neg_mul_add(F64x2 a, F64x2 b, F64x2 c) noexcept {
    return {_mm_sub_pd(c.value, _mm_mul_pd(a.value, b.value))};
}
[[nodiscard]] inline F64x2 swap_lanes(F64x2 v) noexcept {
    return {_mm_shuffle_pd(v.value, v.value, 1)};
}

struct F32x4 {
    __m128 value;
};

[[nodiscard]] inline F32x4 load_f32x4(const float* ptr) noexcept {
    return {_mm_loadu_ps(ptr)};
}
inline void store_f32x4(float* ptr, F32x4 v) noexcept {
    _mm_storeu_ps(ptr, v.value);
}
[[nodiscard]] inline F32x4 splat_f32x4(float scalar) noexcept {
    return {_mm_set1_ps(scalar)};
}
[[nodiscard]] inline F32x4 mul_add(F32x4 a, F32x4 b, F32x4 c) noexcept {
    return {_mm_add_ps(c.value, _mm_mul_ps(a.value, b.value))};
}
[[nodiscard]] inline F32x4 max(F32x4 a, F32x4 b) noexcept {
    return {_mm_max_ps(a.value, b.value)};
}

#else

struct F64x2 {
    double v0;
    double v1;
};

[[nodiscard]] inline F64x2 load_f64x2(const double* ptr) noexcept {
    return {ptr[0], ptr[1]};
}
inline void store_f64x2(double* ptr, F64x2 v) noexcept {
    ptr[0] = v.v0;
    ptr[1] = v.v1;
}
[[nodiscard]] inline F64x2 splat_f64x2(double scalar) noexcept {
    return {scalar, scalar};
}
[[nodiscard]] inline F64x2 add(F64x2 a, F64x2 b) noexcept {
    return {a.v0 + b.v0, a.v1 + b.v1};
}
[[nodiscard]] inline F64x2 sub(F64x2 a, F64x2 b) noexcept {
    return {a.v0 - b.v0, a.v1 - b.v1};
}
[[nodiscard]] inline F64x2 mul(F64x2 a, F64x2 b) noexcept {
    return {a.v0 * b.v0, a.v1 * b.v1};
}
[[nodiscard]] inline F64x2 mul_add(F64x2 a, F64x2 b, F64x2 c) noexcept {
    return {c.v0 + a.v0 * b.v0, c.v1 + a.v1 * b.v1};
}
[[nodiscard]] inline F64x2 neg_mul_add(F64x2 a, F64x2 b, F64x2 c) noexcept {
    return {c.v0 - a.v0 * b.v0, c.v1 - a.v1 * b.v1};
}
[[nodiscard]] inline F64x2 swap_lanes(F64x2 v) noexcept {
    return {v.v1, v.v0};
}

struct F32x4 {
    float v0;
    float v1;
    float v2;
    float v3;
};

[[nodiscard]] inline F32x4 load_f32x4(const float* ptr) noexcept {
    return {ptr[0], ptr[1], ptr[2], ptr[3]};
}
inline void store_f32x4(float* ptr, F32x4 v) noexcept {
    ptr[0] = v.v0;
    ptr[1] = v.v1;
    ptr[2] = v.v2;
    ptr[3] = v.v3;
}
[[nodiscard]] inline F32x4 splat_f32x4(float scalar) noexcept {
    return {scalar, scalar, scalar, scalar};
}
[[nodiscard]] inline F32x4 mul_add(F32x4 a, F32x4 b, F32x4 c) noexcept {
    return {c.v0 + a.v0 * b.v0, c.v1 + a.v1 * b.v1, c.v2 + a.v2 * b.v2, c.v3 + a.v3 * b.v3};
}
[[nodiscard]] inline F32x4 max(F32x4 a, F32x4 b) noexcept {
    return {std::max(a.v0, b.v0), std::max(a.v1, b.v1), std::max(a.v2, b.v2), std::max(a.v3, b.v3)};
}

#endif

}  // namespace pulsevad::detail::simd
