cmake_minimum_required(VERSION 3.16)
project(linearpost LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The kernel uses per-function AVX2 target attributes with runtime dispatch,
# so no global -march=native is required. -ffp-contract=off keeps the fused
# add/mul roundings identical to the float32 reference.
add_library(linearpost SHARED src/kernel.cpp)
target_include_directories(linearpost PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(linearpost PRIVATE
    -ffp-contract=off
    -Wall -Wextra -Wpedantic
)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(linearpost PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(linearpost PRIVATE HAVE_OPENMP=1)
endif()

option(LINEARPOST_BUILD_TESTS "Build native contract tests" ON)
if(LINEARPOST_BUILD_TESTS)
    enable_testing()
    add_executable(linearpost_native_tests tests/cpp/test_kernel.cpp)
    target_link_libraries(linearpost_native_tests PRIVATE linearpost)
    # The test includes the header and calls the C ABI; linking the shared
    # library exercises exactly the symbol surface used by ctypes.
    add_test(NAME native_contract COMMAND linearpost_native_tests)

    add_executable(linearpost_asan_tests tests/cpp/test_kernel.cpp)
    target_include_directories(linearpost_asan_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(linearpost_asan_tests PRIVATE
        -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off)
    target_link_options(linearpost_asan_tests PRIVATE
        -fsanitize=address,undefined)
    target_sources(linearpost_asan_tests PRIVATE src/kernel.cpp)
    add_test(NAME native_asan COMMAND linearpost_asan_tests)
endif()

# Convenience: copy the library next to build.sh's expected location is not
# done; the Python loader also searches ${CMAKE_BINARY_DIR}.
message(STATUS "linearpost library target: linearpost (${CMAKE_BUILD_TYPE})")
