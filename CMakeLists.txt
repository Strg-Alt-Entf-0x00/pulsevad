cmake_minimum_required(VERSION 3.21)
project(PulseVAD VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
include(FetchContent)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(PULSEVAD_BUILD_EXAMPLES "Build the standalone usage examples" ${PROJECT_IS_TOP_LEVEL})
option(PULSEVAD_BUILD_WASAPI_MANUAL_TEST
    "Build the optional Windows WASAPI microphone manual test" OFF)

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

option(PULSEVAD_BUILD_BENCHMARKS
    "Build optional public PulseVAD benchmarks" OFF)

if(PULSEVAD_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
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

if(PULSEVAD_BUILD_WASAPI_MANUAL_TEST)
    if(NOT WIN32 OR NOT MSVC)
        message(FATAL_ERROR "The WASAPI microphone manual test requires Windows and MSVC")
    endif()

    set(WASAPI_BUILD_EXAMPLES OFF CACHE BOOL "Disable WASAPI examples" FORCE)
    set(WASAPI_BUILD_TESTS OFF CACHE BOOL "Disable WASAPI tests" FORCE)
    FetchContent_Declare(wasapi
        GIT_REPOSITORY https://github.com/Strg-Alt-Entf-0x00/windows-audio-session-api.git
        GIT_TAG 50f675939e973794827d321d7cac36355be1b010
    )
    FetchContent_MakeAvailable(wasapi)
    set_property(DIRECTORY "${wasapi_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
endif()

if(BUILD_TESTING OR PULSEVAD_BUILD_WASAPI_MANUAL_TEST)
    add_subdirectory(tests)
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

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _pulsevad_package_architecture)
if(_pulsevad_package_architecture MATCHES "^(amd64|x86_64)$")
    set(_pulsevad_package_architecture "x64")
elseif(_pulsevad_package_architecture MATCHES "^(arm64|aarch64)$")
    set(_pulsevad_package_architecture "arm64")
elseif(_pulsevad_package_architecture MATCHES "^(win32|x86|i[3-6]86)$")
    set(_pulsevad_package_architecture "x86")
endif()
set(CPACK_GENERATOR "ZIP")
set(CPACK_PACKAGE_NAME "PulseVAD")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_FILE_NAME
    "PulseVAD-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${_pulsevad_package_architecture}")
include(CPack)
