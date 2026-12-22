cmake_minimum_required(VERSION 3.21)

add_executable(pulsevad-benchmark
    benchmark_pulsevad.cpp
    "${PROJECT_SOURCE_DIR}/examples/pulsevad_wav_inference/wav_reader.cpp"
)
target_link_libraries(pulsevad-benchmark PRIVATE PulseVAD::pulsevad)
target_include_directories(pulsevad-benchmark PRIVATE
    "${PROJECT_SOURCE_DIR}/examples/pulsevad_wav_inference"
)
target_compile_features(pulsevad-benchmark PRIVATE cxx_std_20)

find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short=12 HEAD
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        OUTPUT_VARIABLE PULSEVAD_SOURCE_REVISION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        OUTPUT_VARIABLE PULSEVAD_SOURCE_STATUS
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()
if(NOT PULSEVAD_SOURCE_REVISION)
    set(PULSEVAD_SOURCE_REVISION "unknown")
endif()
if(PULSEVAD_SOURCE_STATUS)
    set(PULSEVAD_SOURCE_DIRTY "true")
else()
    set(PULSEVAD_SOURCE_DIRTY "false")
endif()
target_compile_definitions(pulsevad-benchmark PRIVATE
    PULSEVAD_BENCHMARK_VERSION="${PROJECT_VERSION}"
    PULSEVAD_BENCHMARK_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PULSEVAD_BENCHMARK_REVISION="${PULSEVAD_SOURCE_REVISION}"
    PULSEVAD_BENCHMARK_DIRTY="${PULSEVAD_SOURCE_DIRTY}"
    PULSEVAD_BENCHMARK_BUILD_TYPE="$<CONFIG>"
)

if(MSVC)
    target_compile_options(pulsevad-benchmark PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad-benchmark PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
