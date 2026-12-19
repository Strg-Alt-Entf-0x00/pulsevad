add_executable(
    pulsevad-manual-wasapi-microphone
    wasapi_microphone/main.cpp
)
target_link_libraries(
    pulsevad-manual-wasapi-microphone
    PRIVATE PulseVAD::pulsevad wasapi
)
target_compile_features(pulsevad-manual-wasapi-microphone PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(
        pulsevad-manual-wasapi-microphone
        PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(
        pulsevad-manual-wasapi-microphone
        PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
