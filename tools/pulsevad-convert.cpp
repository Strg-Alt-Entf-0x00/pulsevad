#include <pulsevad/converter.hpp>

#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc == 2) {
        const std::string option(argv[1]);
        if (option == "--help" || option == "-h") {
            std::cout
                << "Usage:\n"
                << "  pulsevad-convert official <checkpoint.pth> <mel.npy> <output.pulsevad>\n"
                << "  pulsevad-convert header <model.safetensors> <mel.npy> <output.hpp>\n";
            return 0;
        }
    }
    if (argc != 5) {
        std::cerr << "Use --help for usage.\n";
        return 2;
    }

    const std::string mode(argv[1]);
    const std::filesystem::path input(argv[2]);
    const std::filesystem::path mel(argv[3]);
    const std::filesystem::path output(argv[4]);
    try {
        if (mode == "official") {
            pulsevad::convert_official_model({
                input,
                mel,
                output,
            });
        } else if (mode == "header") {
            pulsevad::convert_model({
                input,
                mel,
                output,
            });
        } else {
            std::cerr << "Unknown conversion mode: " << mode << '\n';
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Conversion failed: " << error.what() << '\n';
        return 1;
    }
}
