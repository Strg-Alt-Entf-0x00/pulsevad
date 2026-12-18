cmake_minimum_required(VERSION 3.21)
project(PulseVADPackageConsumer LANGUAGES CXX)

include(CTest)
find_package(PulseVAD CONFIG REQUIRED)

add_executable(pulsevad-package-consumer main.cpp)
target_link_libraries(pulsevad-package-consumer PRIVATE PulseVAD::converter)

if(BUILD_TESTING)
    add_test(NAME PulseVADInstalledPackage COMMAND pulsevad-package-consumer)
endif()
