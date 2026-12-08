cmake_minimum_required(VERSION 3.21)
project(PulseVAD VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

option(PULSEVAD_BUILD_EXAMPLES "Build the standalone usage examples" ${PROJECT_IS_TOP_LEVEL})
set(PULSEVAD_WASAPI_SOURCE_DIR "" CACHE PATH
    "Optional local windows-audio-session-api source directory for the microphone example")

add_library(pulsevad STATIC
    src/frontend.cpp
    src/inference.cpp
    src/pulsevad.cpp
)
add_library(PulseVAD::pulsevad ALIAS pulsevad)

target_compile_features(pulsevad PUBLIC cxx_std_20)
target_include_directories(pulsevad
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(pulsevad PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(BUILD_TESTING)
    add_executable(pulsevad-tests tests/test_pulsevad.cpp)
    target_link_libraries(pulsevad-tests PRIVATE PulseVAD::pulsevad)
    target_include_directories(pulsevad-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    if(MSVC)
        target_compile_options(pulsevad-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(pulsevad-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME pulsevad-tests COMMAND pulsevad-tests)

    add_executable(pulsevad-wav-tests
        tests/test_wav_reader.cpp
        examples/pulsevad_wav_inference/wav_reader.cpp
    )
    target_compile_features(pulsevad-wav-tests PRIVATE cxx_std_20)
    target_include_directories(
        pulsevad-wav-tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/pulsevad_wav_inference)
    if(MSVC)
        target_compile_options(pulsevad-wav-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(pulsevad-wav-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME pulsevad-wav-tests COMMAND pulsevad-wav-tests)

    set(PULSEVAD_AUDIO_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.data/raw/audio")
    file(GLOB_RECURSE PULSEVAD_AUDIO_FIXTURES
        CONFIGURE_DEPENDS
        "${PULSEVAD_AUDIO_FIXTURE_DIR}/*.wav")
    if(PULSEVAD_AUDIO_FIXTURES)
        add_executable(pulsevad-audio-fixture-tests
            tests/test_audio_fixtures.cpp
            examples/pulsevad_wav_inference/wav_reader.cpp
        )
        target_compile_features(pulsevad-audio-fixture-tests PRIVATE cxx_std_20)
        target_link_libraries(pulsevad-audio-fixture-tests PRIVATE PulseVAD::pulsevad)
        target_include_directories(
            pulsevad-audio-fixture-tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/pulsevad_wav_inference)
        if(MSVC)
            target_compile_options(
                pulsevad-audio-fixture-tests
                PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
        else()
            target_compile_options(
                pulsevad-audio-fixture-tests
                PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(
            NAME pulsevad-audio-fixtures
            COMMAND pulsevad-audio-fixture-tests "${PULSEVAD_AUDIO_FIXTURE_DIR}")
    endif()
endif()

add_executable(pulsevad-bench EXCLUDE_FROM_ALL benchmarks/bench_pulsevad.cpp)
target_link_libraries(pulsevad-bench PRIVATE PulseVAD::pulsevad)
if(MSVC)
    target_compile_options(pulsevad-bench PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad-bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(PULSEVAD_BUILD_EXAMPLES)
    add_executable(pulsevad-basic examples/pulsevad_basic/main.cpp)
    target_link_libraries(pulsevad-basic PRIVATE PulseVAD::pulsevad)

    add_executable(pulsevad-wav-inference
        examples/pulsevad_wav_inference/main.cpp
        examples/pulsevad_wav_inference/wav_reader.cpp
    )
    target_link_libraries(pulsevad-wav-inference PRIVATE PulseVAD::pulsevad)

    if(MSVC)
        target_compile_options(
            pulsevad-basic PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
        target_compile_options(
            pulsevad-wav-inference PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(
            pulsevad-basic PRIVATE -Wall -Wextra -Wpedantic -Werror)
        target_compile_options(
            pulsevad-wav-inference PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

if(PULSEVAD_WASAPI_SOURCE_DIR)
    if(NOT PULSEVAD_BUILD_EXAMPLES)
        message(FATAL_ERROR "The WASAPI microphone example requires PULSEVAD_BUILD_EXAMPLES=ON")
    endif()
    if(NOT WIN32 OR NOT MSVC)
        message(FATAL_ERROR "The WASAPI microphone example requires Windows and MSVC")
    endif()
    if(NOT EXISTS "${PULSEVAD_WASAPI_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR
            "PULSEVAD_WASAPI_SOURCE_DIR must point to the windows-audio-session-api root")
    endif()

    set(WASAPI_BUILD_EXAMPLES OFF)
    set(WASAPI_BUILD_TESTS OFF)
    add_subdirectory(
        "${PULSEVAD_WASAPI_SOURCE_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}/windows-audio-session-api"
        EXCLUDE_FROM_ALL)

    add_executable(
        pulsevad-wasapi-microphone
        examples/pulsevad_wasapi_microphone/main.cpp)
    target_link_libraries(
        pulsevad-wasapi-microphone
        PRIVATE PulseVAD::pulsevad wasapi)
    target_compile_options(
        pulsevad-wasapi-microphone
        PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
endif()
