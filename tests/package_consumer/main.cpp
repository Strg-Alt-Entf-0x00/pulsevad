#include <pulsevad/converter.hpp>
#include <pulsevad/pulsevad.hpp>

#include <stdexcept>

int main() {
    bool header_converter_rejected = false;
    bool runtime_converter_rejected = false;
    bool runtime_loader_rejected = false;
    try {
        pulsevad::convert_model({});
    } catch (const std::exception&) {
        header_converter_rejected = true;
    }
    try {
        pulsevad::convert_official_model({});
    } catch (const std::exception&) {
        runtime_converter_rejected = true;
    }
    try {
        pulsevad::Detector detector("missing.pulsevad");
    } catch (const std::exception&) {
        runtime_loader_rejected = true;
    }
    return header_converter_rejected && runtime_converter_rejected &&
        runtime_loader_rejected ? 0 : 1;
}
