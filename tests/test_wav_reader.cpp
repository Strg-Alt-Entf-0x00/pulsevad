#include "wav_reader.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template <typename Function>
void check_throws(Function&& function, std::string_view message) {
    try {
        function();
        check(false, message);
    } catch (const std::runtime_error&) {
    } catch (...) {
        check(false, message);
    }
}

void append_u16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xffU));
    bytes.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xffU));
}

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
}

void append_id(std::vector<std::uint8_t>& bytes, std::string_view id) {
    for (const char character : id) {
        bytes.push_back(static_cast<std::uint8_t>(character));
    }
}

std::vector<std::uint8_t> make_chunk(
    std::string_view id,
    const std::vector<std::uint8_t>& content) {
    std::vector<std::uint8_t> chunk;
    append_id(chunk, id);
    append_u32(chunk, static_cast<std::uint32_t>(content.size()));
    chunk.insert(chunk.end(), content.begin(), content.end());
    if (content.size() % 2U != 0U) {
        chunk.push_back(0);
    }
    return chunk;
}

std::vector<std::uint8_t> make_format(
    std::uint16_t format_tag = 1,
    std::uint16_t channels = 1,
    std::uint32_t sample_rate = 16'000,
    std::uint16_t bits_per_sample = 16) {
    const auto block_align = static_cast<std::uint16_t>(
        channels * (bits_per_sample / 8U));
    std::vector<std::uint8_t> format;
    append_u16(format, format_tag);
    append_u16(format, channels);
    append_u32(format, sample_rate);
    append_u32(format, sample_rate * block_align);
    append_u16(format, block_align);
    append_u16(format, bits_per_sample);
    return format;
}

std::vector<std::uint8_t> make_pcm_data(
    std::initializer_list<std::uint16_t> samples) {
    std::vector<std::uint8_t> data;
    for (const auto sample : samples) {
        append_u16(data, sample);
    }
    return data;
}

std::vector<std::uint8_t> make_wav(
    const std::vector<std::vector<std::uint8_t>>& chunks) {
    std::vector<std::uint8_t> body;
    append_id(body, "WAVE");
    for (const auto& chunk : chunks) {
        body.insert(body.end(), chunk.begin(), chunk.end());
    }
    std::vector<std::uint8_t> wav;
    append_id(wav, "RIFF");
    append_u32(wav, static_cast<std::uint32_t>(body.size()));
    wav.insert(wav.end(), body.begin(), body.end());
    return wav;
}

std::vector<std::uint8_t> pcm_wav(
    std::uint16_t format_tag = 1,
    std::uint16_t channels = 1,
    std::uint32_t sample_rate = 16'000,
    std::uint16_t bits_per_sample = 16) {
    return make_wav({
        make_chunk("fmt ", make_format(format_tag, channels, sample_rate, bits_per_sample)),
        make_chunk("data", make_pcm_data({0x8000U, 0x0000U, 0x7fffU})),
    });
}

class TemporaryDirectory final {
public:
    TemporaryDirectory() {
        std::random_device random;
        for (int attempt = 0; attempt < 8; ++attempt) {
            path_ = std::filesystem::temp_directory_path() /
                ("pulsevad-wav-test-" + std::to_string(random()));
            std::error_code error;
            if (std::filesystem::create_directory(path_, error)) {
                return;
            }
            if (error) {
                throw std::runtime_error("Could not create temporary test directory");
            }
        }
        throw std::runtime_error("Could not allocate a unique test directory");
    }

    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    [[nodiscard]] std::filesystem::path write(
        std::string_view name,
        const std::vector<std::uint8_t>& contents) const {
        const auto path = path_ / name;
        std::ofstream output(path, std::ios::binary);
        if (!output ||
            !output.write(
                reinterpret_cast<const char*>(contents.data()),
                static_cast<std::streamsize>(contents.size()))) {
            throw std::runtime_error("Could not write temporary WAV fixture");
        }
        return path;
    }

private:
    std::filesystem::path path_;
};

void test_pcm_conversion_and_unknown_chunks(const TemporaryDirectory& temporary) {
    const auto valid_with_extra_chunk = make_wav({
        make_chunk("data", make_pcm_data({0x8000U, 0x0000U, 0x7fffU})),
        make_chunk("JUNK", {0x41U}),
        make_chunk("fmt ", make_format()),
    });
    const auto path = temporary.write("valid.wav", valid_with_extra_chunk);
    const auto samples = pulsevad::examples::read_pcm16_mono_16khz_wav(path);
    check(samples.size() == 3, "Reader decodes every PCM16 sample");
    if (samples.size() == 3) {
        check(samples[0] == -1.0F, "Reader maps minimum PCM16 sample to -1");
        check(samples[1] == 0.0F, "Reader maps zero PCM16 sample to zero");
        check(samples[2] == 32767.0F / 32768.0F,
              "Reader normalizes maximum PCM16 sample");
    }
}

void test_rejects_unsupported_and_malformed_wavs(
    const TemporaryDirectory& temporary) {
    const auto stereo = temporary.write("stereo.wav", pcm_wav(1, 2));
    check_throws(
        [&] { static_cast<void>(pulsevad::examples::read_pcm16_mono_16khz_wav(stereo)); },
        "Reader rejects stereo WAV");

    const auto wrong_rate = temporary.write("wrong-rate.wav", pcm_wav(1, 1, 44'100));
    check_throws(
        [&] { static_cast<void>(pulsevad::examples::read_pcm16_mono_16khz_wav(wrong_rate)); },
        "Reader rejects non-16-kHz WAV");

    const auto float_audio = temporary.write("float.wav", pcm_wav(3));
    check_throws(
        [&] { static_cast<void>(pulsevad::examples::read_pcm16_mono_16khz_wav(float_audio)); },
        "Reader rejects non-PCM audio");

    const auto odd_data = temporary.write(
        "odd-data.wav",
        make_wav({
            make_chunk("fmt ", make_format()),
            make_chunk("data", {0x01U}),
        }));
    check_throws(
        [&] { static_cast<void>(pulsevad::examples::read_pcm16_mono_16khz_wav(odd_data)); },
        "Reader rejects incomplete PCM samples");

    auto invalid_riff = pcm_wav();
    invalid_riff[4] = 0xffU;
    invalid_riff[5] = 0xffU;
    invalid_riff[6] = 0xffU;
    invalid_riff[7] = 0xffU;
    const auto invalid_riff_path = temporary.write("invalid-riff.wav", invalid_riff);
    check_throws(
        [&] {
            static_cast<void>(
                pulsevad::examples::read_pcm16_mono_16khz_wav(invalid_riff_path));
        },
        "Reader rejects a RIFF boundary outside the file");

    const auto truncated = temporary.write("truncated.wav", {'R', 'I', 'F', 'F'});
    check_throws(
        [&] { static_cast<void>(pulsevad::examples::read_pcm16_mono_16khz_wav(truncated)); },
        "Reader rejects a truncated RIFF header");
}

}  // namespace

int main() {
    try {
        TemporaryDirectory temporary;
        test_pcm_conversion_and_unknown_chunks(temporary);
        test_rejects_unsupported_and_malformed_wavs(temporary);
    } catch (const std::exception& exception) {
        std::cerr << "FAIL: unexpected test exception: " << exception.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " test assertion(s) failed\n";
        return 1;
    }
    std::cout << "All WAV reader tests passed\n";
    return 0;
}
