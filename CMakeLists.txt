cmake_minimum_required(VERSION 3.21)
project(PulseVAD VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
include(FetchContent)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(PULSEVAD_BUILD_EXAMPLES "Build the standalone usage examples" ${PROJECT_IS_TOP_LEVEL})
option(PULSEVAD_BUILD_WASAPI_EXAMPLE
    "Build the optional WASAPI microphone example from its pinned Git repository" OFF)

add_library(pulsevad STATIC
    src/frontend.cpp
    src/inference.cpp
    src/model_format.cpp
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

add_library(pulsevad-converter STATIC
    src/converter/converter.cpp
    src/converter/runtime_model_converter.cpp
)
add_library(PulseVAD::converter ALIAS pulsevad-converter)
set_target_properties(pulsevad-converter PROPERTIES EXPORT_NAME converter)
target_compile_features(pulsevad-converter PUBLIC cxx_std_20)
target_include_directories(pulsevad-converter
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(pulsevad-converter PUBLIC PulseVAD::pulsevad)
if(MSVC)
    target_compile_options(pulsevad-converter PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad-converter PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

add_executable(pulsevad-convert tools/pulsevad-convert.cpp)
target_link_libraries(pulsevad-convert PRIVATE PulseVAD::converter)
target_compile_features(pulsevad-convert PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(pulsevad-convert PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad-convert PRIVATE -Wall -Wextra -Wpedantic -Werror)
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

    add_executable(pulsevad-converter-tests tests/test_converter.cpp)
    target_link_libraries(pulsevad-converter-tests PRIVATE PulseVAD::converter)
    if(MSVC)
        target_compile_options(
            pulsevad-converter-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(
            pulsevad-converter-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(
        NAME pulsevad-converter-tests
        COMMAND pulsevad-converter-tests
            "${CMAKE_CURRENT_BINARY_DIR}/converter-test-output"
            "${CMAKE_COMMAND}"
            "${CMAKE_GENERATOR}"
            "${CMAKE_GENERATOR_PLATFORM}"
            "${CMAKE_GENERATOR_TOOLSET}"
            "${CMAKE_CXX_COMPILER}")

    set(PULSEVAD_PINNED_CHECKPOINT
        "${CMAKE_CURRENT_SOURCE_DIR}/.models/py/pulsevad_2.1k.pth")
    set(PULSEVAD_PINNED_FILTERBANK
        "${CMAKE_CURRENT_SOURCE_DIR}/.models/py/mel_filterbank.npy")
    if(EXISTS "${PULSEVAD_PINNED_CHECKPOINT}" AND EXISTS "${PULSEVAD_PINNED_FILTERBANK}")
        add_executable(pulsevad-runtime-converter-tests tests/test_runtime_converter.cpp)
        target_link_libraries(pulsevad-runtime-converter-tests PRIVATE PulseVAD::converter)
        target_compile_features(pulsevad-runtime-converter-tests PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(
                pulsevad-runtime-converter-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
        else()
            target_compile_options(
                pulsevad-runtime-converter-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(
            NAME pulsevad-official-runtime-conversion
            COMMAND pulsevad-runtime-converter-tests
                "${PULSEVAD_PINNED_CHECKPOINT}"
                "${PULSEVAD_PINNED_FILTERBANK}"
                "${CMAKE_CURRENT_BINARY_DIR}/pulsevad-test-model.pulsevad")
    endif()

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

option(PULSEVAD_BUILD_BENCHMARK_TOOLS
    "Build developer-only hidden PulseVAD benchmark tools" OFF)

if(PULSEVAD_BUILD_BENCHMARK_TOOLS)
    add_executable(pulsevad-bench EXCLUDE_FROM_ALL
        .tools-cpp/bench_pulsevad.cpp)
    target_link_libraries(pulsevad-bench PRIVATE PulseVAD::pulsevad)
    if(MSVC)
        target_compile_options(pulsevad-bench PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(pulsevad-bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()

    add_executable(pulsevad-corpus-bench EXCLUDE_FROM_ALL
        .tools-cpp/bench_pulsevad_corpus.cpp
        examples/pulsevad_wav_inference/wav_reader.cpp
    )
    target_link_libraries(pulsevad-corpus-bench PRIVATE PulseVAD::pulsevad)
    target_include_directories(
        pulsevad-corpus-bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/pulsevad_wav_inference)
    target_compile_features(pulsevad-corpus-bench PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(
            pulsevad-corpus-bench PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
    else()
        target_compile_options(
            pulsevad-corpus-bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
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

if(PULSEVAD_BUILD_WASAPI_EXAMPLE)
    if(NOT PULSEVAD_BUILD_EXAMPLES)
        message(FATAL_ERROR "The WASAPI microphone example requires PULSEVAD_BUILD_EXAMPLES=ON")
    endif()
    if(NOT WIN32 OR NOT MSVC)
        message(FATAL_ERROR "The WASAPI microphone example requires Windows and MSVC")
    endif()

    set(WASAPI_BUILD_EXAMPLES OFF CACHE BOOL "Disable WASAPI examples" FORCE)
    set(WASAPI_BUILD_TESTS OFF CACHE BOOL "Disable WASAPI tests" FORCE)
    FetchContent_Declare(wasapi
        GIT_REPOSITORY https://github.com/Strg-Alt-Entf-0x00/windows-audio-session-api.git
        GIT_TAG 50f675939e973794827d321d7cac36355be1b010
    )
    FetchContent_MakeAvailable(wasapi)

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

install(TARGETS pulsevad pulsevad-converter pulsevad-convert
    EXPORT PulseVADTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
configure_package_config_file(
    cmake/PulseVADConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/PulseVADConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/PulseVAD"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/PulseVADConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(EXPORT PulseVADTargets
    FILE PulseVADTargets.cmake
    NAMESPACE PulseVAD::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/PulseVAD"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/PulseVADConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PulseVADConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/PulseVAD"
)
install(DIRECTORY include/pulsevad
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/PulseVAD
)
