#include "frontend.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>

namespace pulsevad::detail {
namespace {

constexpr int fft_size = 512;
constexpr int fft_half = fft_size / 2;
constexpr int rfft_size = fft_half;
constexpr int fft_window_size = 400;
constexpr int fft_hop_size = 160;
constexpr int fft_window_offset = (fft_size - fft_window_size) / 2;
constexpr int reflect_padding = fft_size / 2;
constexpr float preemphasis_alpha = 0.97F;
constexpr double epsilon = 1.0e-5;

struct FrontendTables {
    alignas(16) std::array<double, fft_window_size> hann{};
    std::array<std::uint8_t, rfft_size> rev4{};
    alignas(16) std::array<double, 4 * 3> tw4_re{};
    alignas(16) std::array<double, 4 * 3> tw4_im{};
    alignas(16) std::array<double, 16 * 3> tw16_re{};
    alignas(16) std::array<double, 16 * 3> tw16_im{};
    alignas(16) std::array<double, 64 * 3> tw64_re{};
    alignas(16) std::array<double, 64 * 3> tw64_im{};
    alignas(16) std::array<double, rfft_size / 2> unpack_re{};
    alignas(16) std::array<double, rfft_size / 2> unpack_im{};

    FrontendTables() {
        constexpr double two_pi = 2.0 * std::numbers::pi_v<double>;
        for (std::size_t i = 0; i < hann.size(); ++i) {
            hann[i] = 0.5 - 0.5 * std::cos(
                two_pi * static_cast<double>(i) / static_cast<double>(fft_window_size));
        }

        // Base-4 digit reversal for a 256-point (4^4) radix-4 complex FFT.
        for (int i = 0; i < rfft_size; ++i) {
            int value = i;
            int reversed = 0;
            for (int digit = 0; digit < 4; ++digit) {
                reversed = (reversed << 2) | (value & 3);
                value >>= 2;
            }
            rev4[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(reversed);
        }

        auto fill_twiddles = [&](int quarter, auto& re, auto& im) {
            const int length = quarter * 4;
            for (int j = 0; j < quarter; ++j) {
                const double angle = -two_pi * static_cast<double>(j) /
                                     static_cast<double>(length);
                const auto index = static_cast<std::size_t>(j);
                const auto q = static_cast<std::size_t>(quarter);
                re[index] = std::cos(angle);
                im[index] = std::sin(angle);
                re[q + index] = std::cos(2.0 * angle);
                im[q + index] = std::sin(2.0 * angle);
                re[2U * q + index] = std::cos(3.0 * angle);
                im[2U * q + index] = std::sin(3.0 * angle);
            }
        };
        fill_twiddles(4, tw4_re, tw4_im);
        fill_twiddles(16, tw16_re, tw16_im);
        fill_twiddles(64, tw64_re, tw64_im);

        for (int k = 1; k < rfft_size / 2; ++k) {
            const double angle = -two_pi * static_cast<double>(k) /
                                 static_cast<double>(fft_size);
            unpack_re[static_cast<std::size_t>(k)] = std::cos(angle);
            unpack_im[static_cast<std::size_t>(k)] = std::sin(angle);
        }
    }
};

const FrontendTables& frontend_tables() {
    static const FrontendTables tables;
    return tables;
}

template <int Quarter>
void radix4_stage(
    double* re,
    double* im,
    const double* twiddle_re,
    const double* twiddle_im) noexcept {
    static_assert(Quarter % 2 == 0, "radix4_stage requires an even quarter length");
    constexpr int length = Quarter * 4;
    for (int offset = 0; offset < rfft_size; offset += length) {
        double* r0 = re + offset;
        double* i0 = im + offset;
        for (int j = 0; j < Quarter; j += 2) {
            using simd::add;
            using simd::load_f64x2;
            using simd::mul;
            using simd::mul_add;
            using simd::neg_mul_add;
            using simd::store_f64x2;
            using simd::sub;
            const simd::F64x2 ar = load_f64x2(r0 + j);
            const simd::F64x2 ai = load_f64x2(i0 + j);
            const simd::F64x2 rb = load_f64x2(r0 + j + Quarter);
            const simd::F64x2 ib = load_f64x2(i0 + j + Quarter);
            const simd::F64x2 rc = load_f64x2(r0 + j + 2 * Quarter);
            const simd::F64x2 ic = load_f64x2(i0 + j + 2 * Quarter);
            const simd::F64x2 rd = load_f64x2(r0 + j + 3 * Quarter);
            const simd::F64x2 id = load_f64x2(i0 + j + 3 * Quarter);
            const simd::F64x2 w1r = load_f64x2(twiddle_re + j);
            const simd::F64x2 w1i = load_f64x2(twiddle_im + j);
            const simd::F64x2 w2r = load_f64x2(twiddle_re + Quarter + j);
            const simd::F64x2 w2i = load_f64x2(twiddle_im + Quarter + j);
            const simd::F64x2 w3r = load_f64x2(twiddle_re + 2 * Quarter + j);
            const simd::F64x2 w3i = load_f64x2(twiddle_im + 2 * Quarter + j);
            const simd::F64x2 br = neg_mul_add(ib, w1i, mul(rb, w1r));
            const simd::F64x2 bi = mul_add(ib, w1r, mul(rb, w1i));
            const simd::F64x2 cr = neg_mul_add(ic, w2i, mul(rc, w2r));
            const simd::F64x2 ci = mul_add(ic, w2r, mul(rc, w2i));
            const simd::F64x2 dr = neg_mul_add(id, w3i, mul(rd, w3r));
            const simd::F64x2 di = mul_add(id, w3r, mul(rd, w3i));
            const simd::F64x2 t0r = add(ar, cr);
            const simd::F64x2 t0i = add(ai, ci);
            const simd::F64x2 t1r = sub(ar, cr);
            const simd::F64x2 t1i = sub(ai, ci);
            const simd::F64x2 t2r = add(br, dr);
            const simd::F64x2 t2i = add(bi, di);
            const simd::F64x2 t3r = sub(br, dr);
            const simd::F64x2 t3i = sub(bi, di);
            store_f64x2(r0 + j, add(t0r, t2r));
            store_f64x2(i0 + j, add(t0i, t2i));
            store_f64x2(r0 + j + Quarter, add(t1r, t3i));
            store_f64x2(i0 + j + Quarter, sub(t1i, t3r));
            store_f64x2(r0 + j + 2 * Quarter, sub(t0r, t2r));
            store_f64x2(i0 + j + 2 * Quarter, sub(t0i, t2i));
            store_f64x2(r0 + j + 3 * Quarter, sub(t1r, t3i));
            store_f64x2(i0 + j + 3 * Quarter, add(t1i, t3r));
        }
    }
}

void rfft512_power(
    const double* re_in,
    const double* im_in,
    double* power,
    const FrontendTables& tables) noexcept {
    const double z0r = re_in[0];
    const double z0i = im_in[0];
    const double dc = z0r + z0i;
    const double nyquist = z0r - z0i;
    power[0] = dc * dc;
    power[fft_half] = nyquist * nyquist;
    constexpr int half_rfft = rfft_size / 2;
    power[half_rfft] = re_in[half_rfft] * re_in[half_rfft] +
                       im_in[half_rfft] * im_in[half_rfft];

    const simd::F64x2 half = simd::splat_f64x2(0.5);
    int k = 1;
    for (; k + 1 < half_rfft; k += 2) {
        using simd::add;
        using simd::load_f64x2;
        using simd::mul;
        using simd::mul_add;
        using simd::neg_mul_add;
        using simd::store_f64x2;
        using simd::sub;
        using simd::swap_lanes;
        const int mk_lo = rfft_size - k - 1;
        const simd::F64x2 r1 = load_f64x2(re_in + k);
        const simd::F64x2 i1 = load_f64x2(im_in + k);
        const simd::F64x2 r2 = swap_lanes(load_f64x2(re_in + mk_lo));
        const simd::F64x2 i2 = swap_lanes(load_f64x2(im_in + mk_lo));
        const simd::F64x2 ar = mul(half, add(r1, r2));
        const simd::F64x2 ai = mul(half, sub(i1, i2));
        const simd::F64x2 br = mul(half, add(i1, i2));
        const simd::F64x2 bi = mul(half, sub(r2, r1));
        const simd::F64x2 wr = load_f64x2(tables.unpack_re.data() + k);
        const simd::F64x2 wi = load_f64x2(tables.unpack_im.data() + k);
        const simd::F64x2 tr = neg_mul_add(bi, wi, mul(br, wr));
        const simd::F64x2 ti = mul_add(bi, wr, mul(br, wi));
        const simd::F64x2 x1r = add(ar, tr);
        const simd::F64x2 x1i = add(ai, ti);
        const simd::F64x2 x2r = sub(ar, tr);
        const simd::F64x2 x2i = sub(ai, ti);
        const simd::F64x2 p1 = mul_add(x1i, x1i, mul(x1r, x1r));
        const simd::F64x2 p2 = mul_add(x2i, x2i, mul(x2r, x2r));
        store_f64x2(power + k, p1);
        store_f64x2(power + mk_lo, swap_lanes(p2));
    }
    for (; k < half_rfft; ++k) {
        const int mk = rfft_size - k;
        const double r1 = re_in[k];
        const double i1 = im_in[k];
        const double r2 = re_in[mk];
        const double i2 = im_in[mk];
        const double ar = 0.5 * (r1 + r2);
        const double ai = 0.5 * (i1 - i2);
        const double br = 0.5 * (i1 + i2);
        const double bi = 0.5 * (r2 - r1);
        const double wr = tables.unpack_re[static_cast<std::size_t>(k)];
        const double wi = tables.unpack_im[static_cast<std::size_t>(k)];
        const double tr = br * wr - bi * wi;
        const double ti = br * wi + bi * wr;
        const double x1r = ar + tr;
        const double x1i = ai + ti;
        const double x2r = ar - tr;
        const double x2i = ai - ti;
        power[k] = x1r * x1r + x1i * x1i;
        power[mk] = x2r * x2r + x2i * x2i;
    }
}

void fft256_radix4(
    double* re,
    double* im,
    const FrontendTables& tables) noexcept {
    // Stage 0 (quarter = 1): twiddles are unity, so no multiplications are needed.
    for (int i = 0; i < rfft_size; i += 4) {
        const double ar = re[i];
        const double ai = im[i];
        const double br = re[i + 1];
        const double bi = im[i + 1];
        const double cr = re[i + 2];
        const double ci = im[i + 2];
        const double dr = re[i + 3];
        const double di = im[i + 3];
        const double t0r = ar + cr;
        const double t0i = ai + ci;
        const double t1r = ar - cr;
        const double t1i = ai - ci;
        const double t2r = br + dr;
        const double t2i = bi + di;
        const double t3r = br - dr;
        const double t3i = bi - di;
        re[i] = t0r + t2r;
        im[i] = t0i + t2i;
        re[i + 1] = t1r + t3i;
        im[i + 1] = t1i - t3r;
        re[i + 2] = t0r - t2r;
        im[i + 2] = t0i - t2i;
        re[i + 3] = t1r - t3i;
        im[i + 3] = t1i + t3r;
    }
    radix4_stage<4>(re, im, tables.tw4_re.data(), tables.tw4_im.data());
    radix4_stage<16>(re, im, tables.tw16_re.data(), tables.tw16_im.data());
    radix4_stage<64>(re, im, tables.tw64_re.data(), tables.tw64_im.data());
}

}  // namespace

void extract_features(const float* audio, Features& output, const ModelData& model) {
    if (audio == nullptr) {
        throw std::invalid_argument("PulseVAD audio window must not be null");
    }

    constexpr double alpha = static_cast<double>(preemphasis_alpha);
    constexpr double inv_window_samples = 1.0 / static_cast<double>(window_samples);
    std::array<double, window_samples> emphasized;
    emphasized[0] = static_cast<double>(audio[0]);
    double sum = emphasized[0];
    for (std::size_t i = 1; i < emphasized.size(); ++i) {
        const double value = static_cast<double>(audio[i]) -
                             alpha * static_cast<double>(audio[i - 1]);
        emphasized[i] = value;
        sum += value;
    }
    const double mean = sum * inv_window_samples;

    double squared_sum = 0.0;
    for (const double sample : emphasized) {
        const double difference = sample - mean;
        squared_sum += difference * difference;
    }
    const double inv_standard_deviation =
        1.0 / (std::sqrt(squared_sum * inv_window_samples) + epsilon);

    std::array<float, window_samples + fft_size> padded;
    float* normalized = padded.data() + reflect_padding;
    for (std::size_t i = 0; i < window_samples; ++i) {
        normalized[i] = static_cast<float>(
            (emphasized[i] - mean) * inv_standard_deviation);
    }
    for (int i = 0; i < reflect_padding; ++i) {
        padded[static_cast<std::size_t>(reflect_padding - 1 - i)] =
            normalized[static_cast<std::size_t>(1 + i)];
        normalized[window_samples + static_cast<std::size_t>(i)] =
            normalized[window_samples - 2U - static_cast<std::size_t>(i)];
    }

    const FrontendTables& tables = frontend_tables();
    alignas(16) std::array<double, rfft_size> re;
    alignas(16) std::array<double, rfft_size> im;
    alignas(16) std::array<double, fft_half + 1> power;
    std::array<std::array<double, feature_frames>, feature_bins> log_mel;

    constexpr int start_pair = fft_window_offset / 2;
    constexpr int pair_count = fft_window_size / 2;
    for (int frame = 0; frame < feature_frames; ++frame) {
        re.fill(0.0);
        im.fill(0.0);
        const float* source =
            padded.data() + static_cast<std::size_t>(frame * fft_hop_size + fft_window_offset);
        for (int pair = 0; pair < pair_count; ++pair) {
            const std::size_t destination =
                tables.rev4[static_cast<std::size_t>(start_pair + pair)];
            const std::size_t sample_index = static_cast<std::size_t>(pair * 2);
            re[destination] =
                static_cast<double>(source[sample_index]) * tables.hann[sample_index];
            im[destination] =
                static_cast<double>(source[sample_index + 1U]) * tables.hann[sample_index + 1U];
        }

        fft256_radix4(re.data(), im.data(), tables);
        rfft512_power(re.data(), im.data(), power.data(), tables);

        for (int mel_bin = 0; mel_bin < feature_bins; ++mel_bin) {
            const auto& filter = model.mel_bins[static_cast<std::size_t>(mel_bin)];
            const double* bin_power = power.data() + filter.start;
            const float* weights = model.mel_weights.data() + filter.offset;
            double mel_energy = 0.0;
            for (std::size_t offset = 0; offset < filter.count; ++offset) {
                mel_energy += bin_power[offset] * static_cast<double>(weights[offset]);
            }
            log_mel[static_cast<std::size_t>(mel_bin)]
                   [static_cast<std::size_t>(frame)] = std::log(mel_energy + epsilon);
        }
    }

    constexpr double inv_feature_frames = 1.0 / static_cast<double>(feature_frames);
    for (int mel_bin = 0; mel_bin < feature_bins; ++mel_bin) {
        const auto& values = log_mel[static_cast<std::size_t>(mel_bin)];
        double bin_sum = 0.0;
        for (const double value : values) {
            bin_sum += value;
        }
        const double bin_mean = bin_sum * inv_feature_frames;

        double bin_squared_sum = 0.0;
        for (const double value : values) {
            const double difference = value - bin_mean;
            bin_squared_sum += difference * difference;
        }
        const double inv_bin_standard_deviation =
            1.0 / (std::sqrt(bin_squared_sum * inv_feature_frames) + epsilon);

        float* destination = output.data() + static_cast<std::size_t>(mel_bin * feature_frames);
        for (int frame = 0; frame < feature_frames; ++frame) {
            destination[frame] = static_cast<float>(
                (values[static_cast<std::size_t>(frame)] - bin_mean) *
                inv_bin_standard_deviation);
        }
    }
}

}  // namespace pulsevad::detail
