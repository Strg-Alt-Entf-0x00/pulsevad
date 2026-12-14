cmake_minimum_required(VERSION 3.21)
project(PulseVADPackageConsumer LANGUAGES CXX)

find_package(PulseVAD CONFIG REQUIRED)

add_executable(pulsevad-package-consumer main.cpp)
target_link_libraries(pulsevad-package-consumer PRIVATE PulseVAD::converter)
