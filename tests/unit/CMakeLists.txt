add_executable(pulsevad-tests test_pulsevad.cpp)
target_link_libraries(pulsevad-tests PRIVATE PulseVAD::pulsevad)
target_include_directories(pulsevad-tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
if(MSVC)
    target_compile_options(pulsevad-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME pulsevad-tests COMMAND pulsevad-tests)

add_executable(pulsevad-converter-tests test_converter.cpp)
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
        "${CMAKE_CXX_COMPILER}"
        "${CMAKE_CXX_COMPILER_ID}")

set(PULSEVAD_PINNED_CHECKPOINT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../.models/py/pulsevad_2.1k.pth")
set(PULSEVAD_PINNED_FILTERBANK
    "${CMAKE_CURRENT_SOURCE_DIR}/../../.models/py/mel_filterbank.npy")
if(EXISTS "${PULSEVAD_PINNED_CHECKPOINT}" AND EXISTS "${PULSEVAD_PINNED_FILTERBANK}")
    add_executable(pulsevad-runtime-converter-tests test_runtime_converter.cpp)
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
    test_wav_reader.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/pulsevad_wav_inference/wav_reader.cpp"
)
target_compile_features(pulsevad-wav-tests PRIVATE cxx_std_20)
target_include_directories(
    pulsevad-wav-tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/pulsevad_wav_inference")
if(MSVC)
    target_compile_options(pulsevad-wav-tests PRIVATE /W4 /WX /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(pulsevad-wav-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME pulsevad-wav-tests COMMAND pulsevad-wav-tests)

set(PULSEVAD_AUDIO_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.data/raw/audio")
file(GLOB_RECURSE PULSEVAD_AUDIO_FIXTURES
    CONFIGURE_DEPENDS
    "${PULSEVAD_AUDIO_FIXTURE_DIR}/*.wav")
if(PULSEVAD_AUDIO_FIXTURES)
    add_executable(pulsevad-audio-fixture-tests
        test_audio_fixtures.cpp
        "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/pulsevad_wav_inference/wav_reader.cpp"
    )
    target_compile_features(pulsevad-audio-fixture-tests PRIVATE cxx_std_20)
    target_link_libraries(pulsevad-audio-fixture-tests PRIVATE PulseVAD::pulsevad)
    target_include_directories(
        pulsevad-audio-fixture-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/pulsevad_wav_inference")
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
