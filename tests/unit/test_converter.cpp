#include <pulsevad/converter.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#endif

namespace {

struct TensorFixture {
    std::string key;
    std::vector<std::size_t> shape;
};

const std::vector<TensorFixture>& tensor_fixtures() {
    static const std::vector<TensorFixture> tensors{
        {"adapter.weight", {12, 64, 1}}, {"adapter.bias", {12}},
        {"conv0_dw.weight", {12, 1, 11}},
        {"conv0_pw.weight", {8, 12, 1}}, {"conv0_pw.bias", {8}},
        {"block1.weight", {8, 8, 1}}, {"block1.bias", {8}},
        {"block2.weight", {8, 8, 1}}, {"block2.bias", {8}},
        {"subA_dw.weight", {8, 1, 17}},
        {"subA_pw.weight", {8, 8, 1}}, {"subA_pw.bias", {8}},
        {"subC_dw.weight", {8, 1, 17}},
        {"subC_pw.weight", {8, 8, 1}}, {"subC_pw.bias", {8}},
        {"skip.weight", {8, 8, 1}}, {"skip.bias", {8}},
        {"conv4_dw.weight", {8, 1, 29}},
        {"conv4_pw.weight", {8, 8, 1}}, {"conv4_pw.bias", {8}},
        {"conv5.weight", {8, 8, 1}}, {"conv5.bias", {8}},
        {"classifier.weight", {2, 8}}, {"classifier.bias", {2}},
    };
    return tensors;
}

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void write_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    if (!output) throw std::runtime_error("failed writing test input");
}

void append_u32_le(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
}

void append_u64_le(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
}

std::vector<std::uint8_t> safetensors_fixture(
    bool add_extra, bool nonfinite, bool wrong_shape) {
    struct Descriptor {
        std::string key;
        std::vector<std::size_t> shape;
        std::size_t begin;
        std::size_t end;
        float value;
    };
    std::vector<Descriptor> descriptors;
    std::vector<std::uint8_t> data;
    for (std::size_t tensor_index = 0; tensor_index < tensor_fixtures().size(); ++tensor_index) {
        const TensorFixture& tensor = tensor_fixtures()[tensor_index];
        std::vector<std::size_t> shape = tensor.shape;
        if (wrong_shape && tensor_index == 0) shape = {12, 32, 2};
        std::size_t count = 1;
        for (const std::size_t dimension : shape) count *= dimension;
        const std::size_t begin = data.size();
        const float value = nonfinite && tensor_index == 0 ?
            std::numeric_limits<float>::quiet_NaN() : 0.125F;
        for (std::size_t index = 0; index < count; ++index) {
            append_u32_le(data, std::bit_cast<std::uint32_t>(value));
        }
        descriptors.push_back({tensor.key, std::move(shape), begin, data.size(), value});
    }
    if (add_extra) {
        const std::size_t begin = data.size();
        append_u32_le(data, std::bit_cast<std::uint32_t>(1.0F));
        descriptors.push_back({"extra.weight", {1}, begin, data.size(), 1.0F});
    }
    std::ostringstream json;
    json << '{';
    for (std::size_t index = 0; index < descriptors.size(); ++index) {
        const Descriptor& tensor = descriptors[index];
        if (index != 0) json << ',';
        json << '"' << tensor.key << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t dim = 0; dim < tensor.shape.size(); ++dim) {
            if (dim != 0) json << ',';
            json << tensor.shape[dim];
        }
        json << "],\"data_offsets\":[" << tensor.begin << ',' << tensor.end << "]}";
    }
    json << '}';
    const std::string header = json.str();
    std::vector<std::uint8_t> file;
    append_u64_le(file, static_cast<std::uint64_t>(header.size()));
    file.insert(file.end(), header.begin(), header.end());
    file.insert(file.end(), data.begin(), data.end());
    return file;
}

std::vector<std::uint8_t> npy_fixture(bool gap_filter = false, bool nonfinite = false,
                                      bool negative = false) {
    std::vector<float> values(257U * 64U, 0.0F);
    for (std::size_t mel = 0; mel < 64; ++mel) {
        const std::size_t start = mel * 2;
        const std::size_t count = mel < 52 ? 8 : 7;
        for (std::size_t row = start; row < start + count; ++row) {
            values[row * 64 + mel] = 0.25F;
        }
    }
    if (gap_filter) values[1U * 64] = 0.0F;
    if (nonfinite) values[0] = std::numeric_limits<float>::quiet_NaN();
    if (negative) values[0] = -0.25F;

    std::string header =
        "{'descr': '<f4', 'fortran_order': False, 'shape': (257, 64), }";
    const std::size_t preamble_size = 10;
    while ((preamble_size + header.size() + 1U) % 16U != 0U) header.push_back(' ');
    header.push_back('\n');
    std::vector<std::uint8_t> file{0x93U, 'N', 'U', 'M', 'P', 'Y', 1U, 0U};
    file.push_back(static_cast<std::uint8_t>(header.size() & 0xffU));
    file.push_back(static_cast<std::uint8_t>((header.size() >> 8U) & 0xffU));
    file.insert(file.end(), header.begin(), header.end());
    for (const float value : values) {
        append_u32_le(file, std::bit_cast<std::uint32_t>(value));
    }
    return file;
}

void make_inputs(const std::filesystem::path& directory, bool extra = false,
                 bool nonfinite = false, bool bad_shape = false, bool mel_gap = false,
                 bool mel_nonfinite = false, bool mel_negative = false) {
    write_bytes(directory / "model.safetensors",
                safetensors_fixture(extra, nonfinite, bad_shape));
    write_bytes(directory / "mel.npy", npy_fixture(mel_gap, mel_nonfinite, mel_negative));
}

bool conversion_fails(const pulsevad::ModelConversionOptions& options) {
    try {
        pulsevad::convert_model(options);
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

#ifndef _WIN32
std::string quote_argument(const std::string& argument) {
    std::string quoted = "'";
    for (const char c : argument) {
        if (c == '\'') quoted += "'\\''";
        else quoted += c;
    }
    quoted += '\'';
    return quoted;
}
#endif

void compile_generated_header(const std::filesystem::path& output_directory,
                             const std::string& compiler,
                             const std::string& compiler_id) {
    const std::filesystem::path source = output_directory / "compile_generated.cpp";
    {
        std::ofstream code(source);
        code << "#include \"model_data.hpp\"\n"
             << "static_assert(pulsevad::detail::model::mel_weights.size() == 500);\n"
             << "static_assert(pulsevad::detail::model::mel_bins.size() == 64);\n"
             << "static_assert(pulsevad::detail::model::adapter_weights.size() == 768);\n"
             << "static_assert(pulsevad::detail::model::classifier_bias.size() == 2);\n"
             << "int main() { return pulsevad::detail::model::mel_bins[0].count == 8 ? 0 : 1; }\n";
        if (!code) throw std::runtime_error("failed writing generated-header compile test");
    }
#ifdef _WIN32
    const std::filesystem::path executable = output_directory / "generated-header-check.exe";
    const std::string source_arg = source.string();
    if (compiler_id == "MSVC") {
        char* include_value = nullptr;
        size_t include_length = 0;
        const errno_t include_result =
            _dupenv_s(&include_value, &include_length, "INCLUDE");
        if (include_value != nullptr) {
            std::free(include_value);
        }
        if (include_result != 0 || include_length == 0) {
            std::cout << "Generated-header compile check skipped without a developer compiler environment.\n";
            return;
        }
        const std::string include_arg = "/I" + output_directory.string();
        const std::string output_arg = "/Fe:" + executable.string();
        const char* arguments[] = {
            compiler.c_str(),
            "/nologo",
            "/std:c++20",
            "/EHsc",
            include_arg.c_str(),
            source_arg.c_str(),
            output_arg.c_str(),
            nullptr,
        };
        const intptr_t result = _spawnv(_P_WAIT, compiler.c_str(), arguments);
        if (result != 0) {
            throw std::runtime_error("generated model_data.hpp did not compile");
        }
        return;
    }
    const std::string include_dir = output_directory.string();
    const std::string output_path = executable.string();
    const char* arguments[] = {
        compiler.c_str(),
        "-std=c++20",
        "-I",
        include_dir.c_str(),
        source_arg.c_str(),
        "-o",
        output_path.c_str(),
        nullptr,
    };
    const intptr_t result = _spawnv(_P_WAIT, compiler.c_str(), arguments);
    if (result != 0) {
        throw std::runtime_error("generated model_data.hpp did not compile");
    }
#else
    (void)compiler_id;
    const std::filesystem::path executable = output_directory / "generated-header-check";
    const std::string compile =
        quote_argument(compiler) +
        " -std=c++20 " +
        "-I " + quote_argument(output_directory.string()) + " " +
        quote_argument(source.string()) +
        " -o " + quote_argument(executable.string());
    if (std::system(compile.c_str()) != 0) {
        throw std::runtime_error("generated model_data.hpp did not compile");
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 8, "expected output directory, C++ compiler, and compiler ID");
        const std::filesystem::path root(argv[1]);
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);

        const std::filesystem::path valid = root / "valid";
        std::filesystem::create_directories(valid);
        make_inputs(valid);
        const std::filesystem::path header = valid / "generated" / "model_data.hpp";
        pulsevad::convert_model({valid / "model.safetensors", valid / "mel.npy", header});
        std::ifstream generated(header);
        const std::string contents(
            (std::istreambuf_iterator<char>(generated)), std::istreambuf_iterator<char>());
        require(contents.find("std::array<float, 500> mel_weights") != std::string::npos,
                "generated header missing Mel weights");
        require(contents.find("std::array<MelBin, 64> mel_bins") != std::string::npos,
                "generated header missing Mel bin manifest");
        require(contents.find("std::array<float, 768> adapter_weights") != std::string::npos,
                "generated header missing adapter weights");
        require(contents.find("Checkpoint SHA-256: ") != std::string::npos &&
                    contents.find("Mel filterbank SHA-256: ") != std::string::npos,
                "generated header missing input hashes");
        require(contents.find(
                    "Checkpoint SHA-256: d951cab23617de584fe05ade78e8b3719ff2abdaa826cb61cd74cf264c6ef43a") !=
                    std::string::npos &&
                    contents.find(
                    "Mel filterbank SHA-256: b9917c956c60ee673f6b7c2801059d45ad7ccc6ea21541175acedee7fcb82336") !=
                    std::string::npos,
                "generated input SHA-256 values do not match test fixture digests");
        require(conversion_fails({valid / "model.safetensors", valid / "mel.npy", header}),
                "must not overwrite an existing generated header");
        std::ifstream preserved(header);
        const std::string preserved_contents(
            (std::istreambuf_iterator<char>(preserved)), std::istreambuf_iterator<char>());
        require(preserved_contents == contents, "existing generated header was modified");
        compile_generated_header(header.parent_path(), argv[6], argv[7]);

        const std::array<std::pair<std::string_view, std::array<bool, 6>>, 6> invalid_cases{{
            {"extra tensor", {true, false, false, false, false, false}},
            {"non-finite model value", {false, true, false, false, false, false}},
            {"wrong tensor shape", {false, false, true, false, false, false}},
            {"non-contiguous Mel filter", {false, false, false, true, false, false}},
            {"non-finite Mel value", {false, false, false, false, true, false}},
            {"negative Mel value", {false, false, false, false, false, true}},
        }};
        std::size_t case_index = 0;
        for (const auto& test_case : invalid_cases) {
            const std::filesystem::path directory =
                root / ("invalid-" + std::to_string(case_index++));
            std::filesystem::create_directories(directory);
            make_inputs(directory, test_case.second[0], test_case.second[1],
                        test_case.second[2], test_case.second[3],
                        test_case.second[4], test_case.second[5]);
            require(conversion_fails({directory / "model.safetensors", directory / "mel.npy",
                                      directory / "should-not-exist.hpp"}),
                    test_case.first);
        }

        const std::filesystem::path pickle = root / "not-supported.pth";
        {
            std::ofstream output(pickle, std::ios::binary);
            output << "not a Safetensors file";
        }
        require(conversion_fails({pickle, valid / "mel.npy", root / "pickle.hpp"}),
                "must reject .pth/Pickle source");
        std::cout << "Safetensors converter fixtures and generated header passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
