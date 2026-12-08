#include "wav_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pulsevad::examples {
namespace {

std::uint16_t read_u16(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    return static_cast<std::uint16_t>(bytes[offset]) |
           static_cast<std::uint16_t>(
               static_cast<std::uint16_t>(bytes[offset + 1]) << 8U);
}

std::uint32_t read_u32(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    return static_cast<std::uint32_t>(bytes[offset]) |
           (static_cast<std::uint32_t>(bytes[offset + 1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[offset + 2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[offset + 3]) << 24U);
}

bool has_id(
    const std::vector<std::uint8_t>& bytes,
    std::size_t offset,
    const char (&id)[5]) {
    return bytes[offset] == static_cast<std::uint8_t>(id[0]) &&
           bytes[offset + 1] == static_cast<std::uint8_t>(id[1]) &&
           bytes[offset + 2] == static_cast<std::uint8_t>(id[2]) &&
           bytes[offset + 3] == static_cast<std::uint8_t>(id[3]);
}

[[noreturn]] void invalid_wav(
    const std::filesystem::path& path,
    const std::string& reason) {
    throw std::runtime_error("Invalid WAV file '" + path.string() + "': " + reason);
}

}  // namespace

std::vector<float> read_pcm16_mono_16khz_wav(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("Could not open WAV file: " + path.string());
    }

    const std::streampos end = input.tellg();
    if (end < 0 ||
        static_cast<std::uintmax_t>(end) >
            static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max()) ||
        static_cast<std::uintmax_t>(end) >
            static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        invalid_wav(path, "file size is not representable");
    }
    const auto file_size = static_cast<std::size_t>(end);
    if (file_size < 12) {
        invalid_wav(path, "truncated RIFF header");
    }

    std::vector<std::uint8_t> bytes(file_size);
    input.seekg(0);
    if (!input.read(
            reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("Could not read WAV file: " + path.string());
    }

    if (!has_id(bytes, 0, "RIFF") || !has_id(bytes, 8, "WAVE")) {
        invalid_wav(path, "expected a little-endian RIFF/WAVE container");
    }
    const std::uint32_t riff_size = read_u32(bytes, 4);
    if (riff_size < 4 || static_cast<std::uint64_t>(riff_size) > file_size - 8U) {
        invalid_wav(path, "RIFF size exceeds the file boundary");
    }
    const std::size_t riff_end = 8U + static_cast<std::size_t>(riff_size);

    bool found_format = false;
    bool found_data = false;
    std::uint16_t format_tag = 0;
    std::uint16_t channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint32_t byte_rate = 0;
    std::uint16_t block_align = 0;
    std::uint16_t bits_per_sample = 0;
    std::size_t data_offset = 0;
    std::size_t data_size = 0;

    std::size_t chunk_offset = 12;
    while (chunk_offset < riff_end) {
        if (riff_end - chunk_offset < 8) {
            invalid_wav(path, "truncated chunk header");
        }
        const std::uint32_t chunk_size = read_u32(bytes, chunk_offset + 4);
        const std::size_t content_offset = chunk_offset + 8;
        if (static_cast<std::uint64_t>(chunk_size) > riff_end - content_offset) {
            invalid_wav(path, "chunk size exceeds the RIFF boundary");
        }
        const std::size_t content_size = static_cast<std::size_t>(chunk_size);

        if (has_id(bytes, chunk_offset, "fmt ")) {
            if (found_format) {
                invalid_wav(path, "multiple format chunks are not supported");
            }
            if (content_size < 16) {
                invalid_wav(path, "format chunk is shorter than 16 bytes");
            }
            format_tag = read_u16(bytes, content_offset);
            channels = read_u16(bytes, content_offset + 2);
            sample_rate = read_u32(bytes, content_offset + 4);
            byte_rate = read_u32(bytes, content_offset + 8);
            block_align = read_u16(bytes, content_offset + 12);
            bits_per_sample = read_u16(bytes, content_offset + 14);
            found_format = true;
        } else if (has_id(bytes, chunk_offset, "data")) {
            if (found_data) {
                invalid_wav(path, "multiple data chunks are not supported");
            }
            data_offset = content_offset;
            data_size = content_size;
            found_data = true;
        }

        const std::size_t padded_size =
            content_size + static_cast<std::size_t>(chunk_size & 1U);
        if (padded_size > riff_end - content_offset) {
            invalid_wav(path, "missing RIFF padding byte");
        }
        chunk_offset = content_offset + padded_size;
    }

    if (!found_format || !found_data) {
        invalid_wav(path, "missing format or audio data chunk");
    }
    constexpr std::uint16_t expected_block_align = sizeof(std::int16_t);
    if (format_tag != 1 || channels != 1 || sample_rate != 16'000 ||
        bits_per_sample != 16 || block_align != expected_block_align ||
        byte_rate != sample_rate * block_align) {
        invalid_wav(path, "expected PCM16, mono, 16000 Hz audio");
    }
    if (data_size == 0 || data_size % block_align != 0) {
        invalid_wav(path, "audio data must contain complete, non-empty samples");
    }

    std::vector<float> samples;
    samples.reserve(data_size / block_align);
    for (std::size_t offset = data_offset; offset < data_offset + data_size; offset += 2) {
        const std::uint16_t raw = read_u16(bytes, offset);
        const std::int32_t signed_sample = raw < 0x8000U
            ? static_cast<std::int32_t>(raw)
            : static_cast<std::int32_t>(raw) - 0x1'0000;
        samples.push_back(static_cast<float>(signed_sample) / 32768.0F);
    }
    return samples;
}

}  // namespace pulsevad::examples
