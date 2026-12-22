#include <pulsevad/converter.hpp>

#include "model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace pulsevad {
namespace {

std::atomic<std::uint64_t> temporary_file_counter{0};

struct LayerSpec {
    std::string_view name;
    std::string_view weight_key;
    std::string_view bias_key;
    std::vector<std::size_t> weight_shape;
};

const std::array<LayerSpec, 14> layer_specs{{
    {"adapter", "adapter.weight", "adapter.bias", {12, 64, 1}},
    {"conv0_dw", "conv0_dw.weight", "", {12, 1, 11}},
    {"conv0_pw", "conv0_pw.weight", "conv0_pw.bias", {8, 12, 1}},
    {"block1", "block1.weight", "block1.bias", {8, 8, 1}},
    {"block2", "block2.weight", "block2.bias", {8, 8, 1}},
    {"sub_a_dw", "subA_dw.weight", "", {8, 1, 17}},
    {"sub_a_pw", "subA_pw.weight", "subA_pw.bias", {8, 8, 1}},
    {"sub_c_dw", "subC_dw.weight", "", {8, 1, 17}},
    {"sub_c_pw", "subC_pw.weight", "subC_pw.bias", {8, 8, 1}},
    {"skip", "skip.weight", "skip.bias", {8, 8, 1}},
    {"conv4_dw", "conv4_dw.weight", "", {8, 1, 29}},
    {"conv4_pw", "conv4_pw.weight", "conv4_pw.bias", {8, 8, 1}},
    {"conv5", "conv5.weight", "conv5.bias", {8, 8, 1}},
    {"classifier", "classifier.weight", "classifier.bias", {2, 8}},
}};

struct TensorInfo {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::size_t begin = 0;
    std::size_t end = 0;
};

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open input file: " + path.string());
    }
    input.seekg(0, std::ios::end);
    const std::streamoff length = input.tellg();
    if (length < 0 || static_cast<std::uintmax_t>(length) >
                          static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("input file is too large: " + path.string());
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    if (!bytes.empty()) {
        input.read(reinterpret_cast<char*>(bytes.data()), length);
        if (!input) {
            throw std::runtime_error("failed reading input file: " + path.string());
        }
    }
    return bytes;
}

class JsonParser final {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}

    std::map<std::string, TensorInfo> parse_safetensors_header() {
        expect('{');
        std::map<std::string, TensorInfo> tensors;
        bool first = true;
        while (!consume('}')) {
            if (!first) {
                expect(',');
            }
            first = false;
            const std::string key = parse_string();
            expect(':');
            if (key == "__metadata__") {
                skip_object();
                continue;
            }
            TensorInfo info = parse_tensor_info();
            if (!tensors.emplace(key, std::move(info)).second) {
                fail("duplicate tensor key");
            }
        }
        skip_space();
        if (position_ != text_.size()) {
            fail("trailing bytes in JSON header");
        }
        return tensors;
    }

private:
    [[noreturn]] void fail(const char* message) const {
        throw std::runtime_error(std::string("invalid Safetensors header: ") + message);
    }

    void skip_space() {
        while (position_ < text_.size() &&
               (text_[position_] == ' ' || text_[position_] == '\t' ||
                text_[position_] == '\r' || text_[position_] == '\n')) {
            ++position_;
        }
    }

    bool consume(char c) {
        skip_space();
        if (position_ < text_.size() && text_[position_] == c) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) {
            fail("unexpected JSON token");
        }
    }

    std::string parse_string() {
        skip_space();
        if (position_ >= text_.size() || text_[position_++] != '"') {
            fail("expected string");
        }
        std::string result;
        while (position_ < text_.size()) {
            const char c = text_[position_++];
            if (c == '"') {
                return result;
            }
            if (static_cast<unsigned char>(c) < 0x20U) {
                fail("control character in string");
            }
            if (c == '\\') {
                if (position_ >= text_.size()) {
                    fail("unterminated escape");
                }
                const char escape = text_[position_++];
                switch (escape) {
                case '"': result.push_back('"'); break;
                case '\\': result.push_back('\\'); break;
                case '/': result.push_back('/'); break;
                case 'b': result.push_back('\b'); break;
                case 'f': result.push_back('\f'); break;
                case 'n': result.push_back('\n'); break;
                case 'r': result.push_back('\r'); break;
                case 't': result.push_back('\t'); break;
                case 'u': {
                    std::uint32_t codepoint = parse_hex_quad();
                    if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
                        if (position_ + 2 > text_.size() || text_[position_] != '\\' ||
                            text_[position_ + 1] != 'u') {
                            fail("invalid Unicode surrogate pair");
                        }
                        position_ += 2;
                        const std::uint32_t low = parse_hex_quad();
                        if (low < 0xdc00U || low > 0xdfffU) {
                            fail("invalid Unicode surrogate pair");
                        }
                        codepoint = 0x10000U + ((codepoint - 0xd800U) << 10U) +
                            (low - 0xdc00U);
                    } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
                        fail("unpaired Unicode surrogate");
                    }
                    if (codepoint <= 0x7fU) {
                        result.push_back(static_cast<char>(codepoint));
                    } else if (codepoint <= 0x7ffU) {
                        result.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
                        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
                    } else if (codepoint <= 0xffffU) {
                        result.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
                        result.push_back(static_cast<char>(
                            0x80U | ((codepoint >> 6U) & 0x3fU)));
                        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
                    } else {
                        result.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
                        result.push_back(static_cast<char>(
                            0x80U | ((codepoint >> 12U) & 0x3fU)));
                        result.push_back(static_cast<char>(
                            0x80U | ((codepoint >> 6U) & 0x3fU)));
                        result.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
                    }
                    break;
                }
                default: fail("unsupported JSON escape in key");
                }
            } else {
                result.push_back(c);
            }
        }
        fail("unterminated string");
    }

    std::size_t parse_size() {
        skip_space();
        if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9') {
            fail("expected non-negative integer");
        }
        std::size_t value = 0;
        while (position_ < text_.size() && text_[position_] >= '0' &&
               text_[position_] <= '9') {
            const std::size_t digit = static_cast<std::size_t>(text_[position_++] - '0');
            if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
                fail("integer overflow");
            }
            value = value * 10 + digit;
        }
        return value;
    }

    std::uint32_t parse_hex_quad() {
        if (text_.size() - position_ < 4) fail("truncated Unicode escape");
        std::uint32_t value = 0;
        for (std::size_t index = 0; index < 4; ++index) {
            const char c = text_[position_++];
            std::uint32_t digit = 0;
            if (c >= '0' && c <= '9') digit = static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') digit = static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') digit = static_cast<std::uint32_t>(c - 'A' + 10);
            else fail("invalid Unicode escape");
            value = (value << 4U) | digit;
        }
        return value;
    }

    std::vector<std::size_t> parse_shape() {
        expect('[');
        std::vector<std::size_t> shape;
        if (consume(']')) {
            return shape;
        }
        do {
            shape.push_back(parse_size());
        } while (consume(','));
        expect(']');
        return shape;
    }

    std::pair<std::size_t, std::size_t> parse_offsets() {
        expect('[');
        const std::size_t begin = parse_size();
        expect(',');
        const std::size_t end = parse_size();
        expect(']');
        return {begin, end};
    }

    TensorInfo parse_tensor_info() {
        expect('{');
        TensorInfo info;
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;
        bool first = true;
        while (!consume('}')) {
            if (!first) {
                expect(',');
            }
            first = false;
            const std::string field = parse_string();
            expect(':');
            if (field == "dtype") {
                if (has_dtype) fail("duplicate dtype field");
                info.dtype = parse_string();
                has_dtype = true;
            } else if (field == "shape") {
                if (has_shape) fail("duplicate shape field");
                info.shape = parse_shape();
                has_shape = true;
            } else if (field == "data_offsets") {
                if (has_offsets) fail("duplicate data_offsets field");
                const auto offsets = parse_offsets();
                info.begin = offsets.first;
                info.end = offsets.second;
                has_offsets = true;
            } else {
                fail("unknown tensor field");
            }
        }
        if (!has_dtype || !has_shape || !has_offsets) {
            fail("incomplete tensor descriptor");
        }
        return info;
    }

    void skip_value() {
        skip_space();
        if (position_ >= text_.size()) fail("unexpected end of metadata");
        if (text_[position_] == '"') {
            (void)parse_string();
        } else if (text_[position_] == '{') {
            skip_object();
        } else if (text_[position_] == '[') {
            ++position_;
            if (!consume(']')) {
                do {
                    skip_value();
                } while (consume(','));
                expect(']');
            }
        } else {
            const std::size_t start = position_;
            while (position_ < text_.size() && text_[position_] != ',' &&
                   text_[position_] != '}' && text_[position_] != ']' &&
                   text_[position_] != ' ' && text_[position_] != '\n' &&
                   text_[position_] != '\r' && text_[position_] != '\t') {
                ++position_;
            }
            if (start == position_) fail("invalid metadata value");
        }
    }

    void skip_object() {
        expect('{');
        if (consume('}')) return;
        do {
            (void)parse_string();
            expect(':');
            skip_value();
        } while (consume(','));
        expect('}');
    }

    std::string_view text_;
    std::size_t position_ = 0;
};

std::uint32_t read_u32_le(const std::uint8_t* data) {
    return static_cast<std::uint32_t>(data[0]) |
           (static_cast<std::uint32_t>(data[1]) << 8U) |
           (static_cast<std::uint32_t>(data[2]) << 16U) |
           (static_cast<std::uint32_t>(data[3]) << 24U);
}

std::uint64_t read_u64_le(const std::uint8_t* data) {
    std::uint64_t value = 0;
    for (unsigned int index = 0; index < 8; ++index) {
        value |= static_cast<std::uint64_t>(data[index]) << (index * 8U);
    }
    return value;
}

std::uint32_t read_u32_be(const std::uint8_t* data) {
    return (static_cast<std::uint32_t>(data[0]) << 24U) |
           (static_cast<std::uint32_t>(data[1]) << 16U) |
           (static_cast<std::uint32_t>(data[2]) << 8U) |
           static_cast<std::uint32_t>(data[3]);
}

std::uint64_t read_u64_be(const std::uint8_t* data) {
    std::uint64_t value = 0;
    for (unsigned int index = 0; index < 8; ++index) {
        value = (value << 8U) | data[index];
    }
    return value;
}

std::size_t element_count(const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    for (const std::size_t dimension : shape) {
        if (dimension != 0 && count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::runtime_error("tensor shape is too large");
        }
        count *= dimension;
    }
    return count;
}

std::size_t dtype_size(const std::string& dtype) {
    if (dtype == "F32") return 4;
    if (dtype == "F64") return 8;
    if (dtype == "F16" || dtype == "BF16") return 2;
    throw std::runtime_error("unsupported Safetensors dtype: " + dtype);
}

float half_to_float(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
    std::uint32_t exponent = (bits >> 10U) & 0x1fU;
    std::uint32_t mantissa = bits & 0x03ffU;
    std::uint32_t output = sign;
    if (exponent == 0) {
        if (mantissa != 0) {
            int shift = 0;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1U;
                ++shift;
            }
            mantissa &= 0x03ffU;
            const std::uint32_t adjusted = static_cast<std::uint32_t>(127 - 15 - shift + 1);
            output |= (adjusted << 23U) | (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        output |= 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent + (127U - 15U);
        output |= (exponent << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(output);
}

std::vector<float> decode_tensor(
    const std::vector<std::uint8_t>& data, const TensorInfo& info) {
    const std::size_t size = dtype_size(info.dtype);
    const std::size_t count = element_count(info.shape);
    if (count > std::numeric_limits<std::size_t>::max() / size ||
        info.end < info.begin || info.end - info.begin != count * size ||
        info.end > data.size()) {
        throw std::runtime_error("Safetensors descriptor has inconsistent data offsets");
    }
    std::vector<float> values;
    values.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::uint8_t* source = data.data() + info.begin + index * size;
        float value = 0.0F;
        if (info.dtype == "F32") {
            value = std::bit_cast<float>(read_u32_le(source));
        } else if (info.dtype == "F64") {
            value = static_cast<float>(std::bit_cast<double>(read_u64_le(source)));
        } else {
            const std::uint16_t bits = static_cast<std::uint16_t>(source[0]) |
                static_cast<std::uint16_t>(static_cast<std::uint16_t>(source[1]) << 8U);
            value = info.dtype == "F16" ? half_to_float(bits) :
                std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("tensor contains non-finite values");
        }
        values.push_back(value);
    }
    return values;
}

std::map<std::string, TensorInfo> read_safetensors(
    const std::vector<std::uint8_t>& file, std::vector<std::uint8_t>& data) {
    if (file.size() < 8) {
        throw std::runtime_error("invalid Safetensors file: missing header length");
    }
    const std::uint64_t header_length = read_u64_le(file.data());
    if (header_length > file.size() - 8) {
        throw std::runtime_error("invalid Safetensors file: header exceeds file size");
    }
    const std::size_t payload_start = 8 + static_cast<std::size_t>(header_length);
    const std::string_view header(
        reinterpret_cast<const char*>(file.data() + 8), static_cast<std::size_t>(header_length));
    JsonParser parser(header);
    auto tensors = parser.parse_safetensors_header();
    data.assign(file.begin() + static_cast<std::ptrdiff_t>(payload_start), file.end());

    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    for (const auto& entry : tensors) {
        const TensorInfo& info = entry.second;
        const std::size_t count = element_count(info.shape);
        const std::size_t size = dtype_size(info.dtype);
        if (count > std::numeric_limits<std::size_t>::max() / size ||
            info.end < info.begin || info.end - info.begin != count * size ||
            info.end > data.size()) {
            throw std::runtime_error("Safetensors descriptor has inconsistent data offsets");
        }
        ranges.emplace_back(info.begin, info.end);
    }
    std::sort(ranges.begin(), ranges.end());
    std::size_t end = 0;
    for (const auto& range : ranges) {
        if (range.first != end) {
            throw std::runtime_error("Safetensors tensor data overlaps or contains gaps");
        }
        end = range.second;
    }
    if (end != data.size()) {
        throw std::runtime_error("Safetensors data has unreferenced bytes");
    }
    return tensors;
}

std::array<std::uint32_t, 64> sha_constants{{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
}};

std::string sha256(const std::vector<std::uint8_t>& input) {
    std::vector<std::uint8_t> bytes = input;
    const std::uint64_t bit_length = static_cast<std::uint64_t>(bytes.size()) * 8U;
    bytes.push_back(0x80U);
    while ((bytes.size() % 64U) != 56U) bytes.push_back(0U);
    for (int shift = 56; shift >= 0; shift -= 8) {
        bytes.push_back(static_cast<std::uint8_t>((bit_length >> shift) & 0xffU));
    }
    std::array<std::uint32_t, 8> state{{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    }};
    for (std::size_t offset = 0; offset < bytes.size(); offset += 64U) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16; ++index) {
            const std::size_t at = offset + index * 4U;
            words[index] = (static_cast<std::uint32_t>(bytes[at]) << 24U) |
                (static_cast<std::uint32_t>(bytes[at + 1]) << 16U) |
                (static_cast<std::uint32_t>(bytes[at + 2]) << 8U) |
                static_cast<std::uint32_t>(bytes[at + 3]);
        }
        for (std::size_t index = 16; index < words.size(); ++index) {
            const std::uint32_t x = words[index - 15];
            const std::uint32_t y = words[index - 2];
            const std::uint32_t s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3U);
            const std::uint32_t s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10U);
            words[index] = words[index - 16] + s0 + words[index - 7] + s1;
        }
        std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (std::size_t index = 0; index < words.size(); ++index) {
            const std::uint32_t sum1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const std::uint32_t choice = (e & f) ^ (~e & g);
            const std::uint32_t temp1 = h + sum1 + choice + sha_constants[index] + words[index];
            const std::uint32_t sum0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = sum0 + majority;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
    std::ostringstream result;
    result.imbue(std::locale::classic());
    result << std::hex << std::setfill('0');
    for (const std::uint32_t word : state) result << std::setw(8) << word;
    return result.str();
}

std::vector<float> read_npy(const std::vector<std::uint8_t>& bytes) {
    static constexpr std::array<std::uint8_t, 6> magic{{0x93U, 'N', 'U', 'M', 'P', 'Y'}};
    if (bytes.size() < 10 || !std::equal(magic.begin(), magic.end(), bytes.begin())) {
        throw std::runtime_error("Mel filterbank must be a non-pickled NumPy .npy file");
    }
    const unsigned int major = bytes[6];
    std::size_t header_start = 0;
    std::size_t header_length = 0;
    if (major == 1) {
        header_start = 10;
        header_length = static_cast<std::size_t>(bytes[8]) |
            (static_cast<std::size_t>(bytes[9]) << 8U);
    } else if (major == 2 || major == 3) {
        if (bytes.size() < 12) throw std::runtime_error("truncated .npy header");
        header_start = 12;
        header_length = static_cast<std::size_t>(read_u32_le(bytes.data() + 8));
    } else {
        throw std::runtime_error("unsupported .npy format version");
    }
    if (header_length > bytes.size() - header_start) {
        throw std::runtime_error("truncated .npy header");
    }
    const std::string header(
        reinterpret_cast<const char*>(bytes.data() + header_start), header_length);
    const auto find_key = [&header](std::string_view key) {
        const std::string single = "'" + std::string(key) + "'";
        const std::string double_quoted = "\"" + std::string(key) + "\"";
        const std::size_t single_at = header.find(single);
        return single_at == std::string::npos ? header.find(double_quoted) : single_at;
    };
    const std::size_t descr_at = find_key("descr");
    const std::size_t fortran_at = find_key("fortran_order");
    const std::size_t shape_at = find_key("shape");
    if (descr_at == std::string::npos || fortran_at == std::string::npos ||
        shape_at == std::string::npos) {
        throw std::runtime_error("invalid .npy header dictionary");
    }
    const std::size_t colon = header.find(':', descr_at + 7);
    if (colon == std::string::npos) {
        throw std::runtime_error("invalid .npy dtype descriptor");
    }
    const std::size_t quote1 = header.find_first_of("'\"", colon + 1);
    const std::size_t quote2 = quote1 == std::string::npos ? std::string::npos :
        header.find(header[quote1], quote1 + 1);
    if (quote1 == std::string::npos || quote2 == std::string::npos) {
        throw std::runtime_error("invalid .npy dtype descriptor");
    }
    const std::string dtype = header.substr(quote1 + 1, quote2 - quote1 - 1);
    const std::size_t fortran_colon = header.find(':', fortran_at);
    std::size_t fortran_value = fortran_colon;
    if (fortran_value != std::string::npos) {
        ++fortran_value;
        while (fortran_value < header.size() &&
               (header[fortran_value] == ' ' || header[fortran_value] == '\t')) {
            ++fortran_value;
        }
    }
    const bool fortran_order = fortran_value != std::string::npos &&
        header.compare(fortran_value, 4, "True") == 0;
    if (fortran_value == std::string::npos ||
        (!fortran_order && header.compare(fortran_value, 5, "False") != 0)) {
        throw std::runtime_error("invalid .npy fortran_order value");
    }
    const std::size_t shape_open = header.find('(', shape_at);
    const std::size_t shape_close = shape_open == std::string::npos ? std::string::npos :
        header.find(')', shape_open);
    if (shape_open == std::string::npos || shape_close == std::string::npos) {
        throw std::runtime_error("invalid .npy shape");
    }
    const std::string shape = header.substr(shape_open + 1, shape_close - shape_open - 1);
    std::istringstream shape_stream(shape);
    shape_stream.imbue(std::locale::classic());
    std::size_t rows = 0, columns = 0;
    char comma = 0;
    if (!(shape_stream >> rows >> comma >> columns) || comma != ',' ||
        rows != 257 || columns != 64) {
        throw std::runtime_error("Expected a (257, 64) Mel filterbank");
    }
    shape_stream >> std::ws;
    if (!shape_stream.eof()) throw std::runtime_error("Expected a rank-2 Mel filterbank");
    if (dtype.size() < 2) throw std::runtime_error("unsupported .npy dtype");
    const char endian = dtype[0];
    if (endian != '<' && endian != '>' && endian != '=') {
        throw std::runtime_error("unsupported .npy byte order");
    }
    const std::string kind_size = dtype.substr(1);
    std::size_t element_size = 0;
    if (kind_size == "f2") element_size = 2;
    else if (kind_size == "f4") element_size = 4;
    else if (kind_size == "f8") element_size = 8;
    else throw std::runtime_error("Mel filterbank dtype must be floating point");
    const std::size_t count = rows * columns;
    if (count > (bytes.size() - header_start - header_length) / element_size ||
        count * element_size != bytes.size() - header_start - header_length) {
        throw std::runtime_error("invalid .npy payload length");
    }
    const std::uint8_t* payload = bytes.data() + header_start + header_length;
    std::vector<float> result(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::uint8_t* source = payload + index * element_size;
        const bool big_endian = endian == '>' ||
            (endian == '=' && std::endian::native == std::endian::big);
        double original_value = 0.0;
        if (element_size == 2) {
            const std::uint16_t bits = big_endian ?
                static_cast<std::uint16_t>((static_cast<std::uint16_t>(source[0]) << 8U) |
                                            source[1]) :
                static_cast<std::uint16_t>(source[0] |
                    (static_cast<std::uint16_t>(source[1]) << 8U));
            original_value = half_to_float(bits);
        } else if (element_size == 4) {
            original_value = std::bit_cast<float>(
                big_endian ? read_u32_be(source) : read_u32_le(source));
        } else {
            original_value = std::bit_cast<double>(
                big_endian ? read_u64_be(source) : read_u64_le(source));
        }
        if (!std::isfinite(original_value)) {
            throw std::runtime_error("Mel filterbank contains non-finite values");
        }
        if (original_value < 0.0) {
            throw std::runtime_error("Mel filterbank weights must be non-negative");
        }
        const float value = static_cast<float>(original_value);
        if (!std::isfinite(value)) {
            throw std::runtime_error("Mel filterbank contains non-finite float32 values");
        }
        const std::size_t destination = fortran_order ?
            (index % rows) * columns + index / rows : index;
        result[destination] = value;
    }
    return result;
}

std::string cpp_float(float value) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::setprecision(9) << std::defaultfloat << value;
    std::string literal = output.str();
    if (literal.find('.') == std::string::npos && literal.find('e') == std::string::npos &&
        literal.find('E') == std::string::npos) {
        literal += ".0";
    }
    return literal + "F";
}

void append_array(std::ostringstream& output, std::string_view name,
                  const std::vector<float>& values) {
    output << "inline constexpr std::array<float, " << values.size() << "> " << name << "{{\n";
    for (std::size_t start = 0; start < values.size(); start += 6) {
        output << "    ";
        const std::size_t end = std::min(start + 6, values.size());
        for (std::size_t index = start; index < end; ++index) {
            if (index != start) output << ", ";
            output << cpp_float(values[index]);
        }
        output << ",\n";
    }
    output << "}};\n";
}

std::string generate_header(const std::vector<std::uint8_t>& model_file,
                            const std::vector<std::uint8_t>& mel_file,
                            const std::map<std::string, TensorInfo>& tensors,
                            const std::vector<std::uint8_t>& model_data,
                            const std::vector<float>& filterbank) {
    std::vector<std::string> expected_keys;
    for (const LayerSpec& layer : layer_specs) {
        expected_keys.emplace_back(layer.weight_key);
        if (!layer.bias_key.empty()) {
            expected_keys.emplace_back(layer.bias_key);
        }
    }
    if (tensors.size() != expected_keys.size()) {
        throw std::runtime_error("Safetensors file does not match the exact model tensor manifest");
    }
    for (const std::string& key : expected_keys) {
        if (tensors.find(key) == tensors.end()) {
            throw std::runtime_error("missing Safetensors tensor: " + key);
        }
    }
    for (const auto& entry : tensors) {
        if (std::find(expected_keys.begin(), expected_keys.end(), entry.first) == expected_keys.end()) {
            throw std::runtime_error("unexpected Safetensors tensor: " + entry.first);
        }
    }

    std::map<std::string, std::vector<float>> values_by_key;
    for (const LayerSpec& layer : layer_specs) {
        const TensorInfo& weights = tensors.at(std::string(layer.weight_key));
        if (weights.shape != layer.weight_shape) {
            throw std::runtime_error("tensor " + std::string(layer.weight_key) +
                                     " has an unexpected shape");
        }
        values_by_key.emplace(std::string(layer.weight_key), decode_tensor(model_data, weights));
        if (!layer.bias_key.empty()) {
            const TensorInfo& bias = tensors.at(std::string(layer.bias_key));
            const std::vector<std::size_t> bias_shape{layer.weight_shape[0]};
            if (bias.shape != bias_shape) {
                throw std::runtime_error("tensor " + std::string(layer.bias_key) +
                                         " has an unexpected shape");
            }
            values_by_key.emplace(std::string(layer.bias_key), decode_tensor(model_data, bias));
        }
    }
    if (filterbank.size() != 257U * 64U) {
        throw std::runtime_error("Expected a (257, 64) Mel filterbank");
    }
    std::vector<float> mel_weights;
    mel_weights.reserve(500);
    struct MelBin { std::size_t start; std::size_t count; std::size_t offset; };
    std::array<MelBin, 64> mel_bins{};
    for (std::size_t mel = 0; mel < 64; ++mel) {
        std::size_t first = 257;
        std::size_t last = 0;
        for (std::size_t row = 0; row < 257; ++row) {
            const float value = filterbank[row * 64 + mel];
            if (value < 0.0F) {
                throw std::runtime_error("Mel filterbank weights must be non-negative");
            }
            if (value != 0.0F) {
                first = std::min(first, row);
                last = row;
            }
        }
        const std::size_t offset = mel_weights.size();
        if (first == 257) {
            mel_bins[mel] = {0, 0, offset};
            continue;
        }
        const std::size_t count = last - first + 1;
        for (std::size_t row = first; row <= last; ++row) {
            const float value = filterbank[row * 64 + mel];
            if (value == 0.0F) {
                throw std::runtime_error("Mel filter " + std::to_string(mel) +
                                         " is not contiguous");
            }
            mel_weights.push_back(value);
        }
        mel_bins[mel] = {first, count, offset};
    }
    if (mel_weights.size() != 500) {
        throw std::runtime_error("Expected 500 sparse Mel weights, got " +
                                 std::to_string(mel_weights.size()));
    }

    std::ostringstream output;
    output << "// Generated by pulsevad::convert_model; do not edit.\n"
           << "// PulseVAD upstream model package 0.1.3, MIT license.\n"
           << "// Checkpoint SHA-256: " << sha256(model_file) << "\n"
           << "// Mel filterbank SHA-256: " << sha256(mel_file) << "\n"
           << "#pragma once\n\n#include <array>\n#include <cstddef>\n#include <cstdint>\n\n"
           << "namespace pulsevad::detail::model {\n"
           << "struct MelBin { std::uint16_t start; std::uint16_t count; std::uint16_t offset; };\n\n";
    append_array(output, "mel_weights", mel_weights);
    output << "\ninline constexpr std::array<MelBin, 64> mel_bins{{\n";
    for (const MelBin& bin : mel_bins) {
        output << "    MelBin{" << bin.start << ", " << bin.count << ", " << bin.offset << "},\n";
    }
    output << "}};\n\n";
    for (const LayerSpec& layer : layer_specs) {
        append_array(output, std::string(layer.name) + "_weights",
                     values_by_key.at(std::string(layer.weight_key)));
        if (!layer.bias_key.empty()) {
            output << '\n';
            append_array(output, std::string(layer.name) + "_bias",
                         values_by_key.at(std::string(layer.bias_key)));
        }
        output << '\n';
    }
    output << "}  // namespace pulsevad::detail::model\n";
    return output.str();
}

}  // namespace

std::vector<float> detail::decode_mel_filterbank(
    const std::vector<std::uint8_t>& bytes) {
    return read_npy(bytes);
}

std::string detail::sha256_hex(const std::vector<std::uint8_t>& bytes) {
    return sha256(bytes);
}

void convert_model(const ModelConversionOptions& options) {
    if (options.safetensors_file.empty() || options.mel_filterbank_npy.empty() ||
        options.output_header.empty()) {
        throw std::runtime_error("Safetensors, Mel filterbank, and output paths are required");
    }
    const auto model_path = std::filesystem::absolute(options.safetensors_file).lexically_normal();
    const auto mel_path = std::filesystem::absolute(options.mel_filterbank_npy).lexically_normal();
    const auto output_path = std::filesystem::absolute(options.output_header).lexically_normal();
    if (output_path == model_path || output_path == mel_path) {
        throw std::runtime_error("output header must not overwrite an input file");
    }
    if (std::filesystem::exists(output_path)) {
        throw std::runtime_error("output header already exists: " + output_path.string());
    }
    const std::vector<std::uint8_t> model_file = read_file(options.safetensors_file);
    const std::vector<std::uint8_t> mel_file = read_file(options.mel_filterbank_npy);
    std::vector<std::uint8_t> model_data;
    const auto tensors = read_safetensors(model_file, model_data);
    const auto filterbank = read_npy(mel_file);
    const std::string header = generate_header(
        model_file, mel_file, tensors, model_data, filterbank);
    if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto temporary_path = output_path.parent_path() /
        (output_path.filename().string() + ".staging-" + std::to_string(nonce) + "-" +
         std::to_string(temporary_file_counter.fetch_add(1)));
    try {
        {
            std::ofstream output(temporary_path, std::ios::binary | std::ios::trunc);
            if (!output) {
                throw std::runtime_error("cannot create staged output header: " +
                                         temporary_path.string());
            }
            output.write(header.data(), static_cast<std::streamsize>(header.size()));
            output.close();
            if (!output) {
                throw std::runtime_error("failed writing staged output header: " +
                                         temporary_path.string());
            }
        }
        std::error_code error;
        std::filesystem::create_hard_link(temporary_path, output_path, error);
        if (error) {
            throw std::runtime_error("cannot publish output header without replacing an existing file: " +
                                     error.message());
        }
        std::filesystem::remove(temporary_path, error);
        if (error) {
            std::error_code rollback_error;
            std::filesystem::remove(output_path, rollback_error);
            throw std::runtime_error("cannot remove staged output header: " + error.message());
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary_path, ignored);
        throw;
    }
}

}  // namespace pulsevad
