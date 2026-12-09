cmake_minimum_required(VERSION 3.16)

project(blocked_bloom_filter LANGUAGES CXX)

add_library(blocked_bloom_filter INTERFACE)
target_include_directories(blocked_bloom_filter INTERFACE include)
target_compile_features(blocked_bloom_filter INTERFACE cxx_std_17)

add_executable(bloom_benchmark src/bloom_benchmark.cpp)
target_link_libraries(bloom_benchmark PRIVATE blocked_bloom_filter)

if(MSVC)
    target_compile_options(bloom_benchmark PRIVATE /O2 /W4)
else()
    target_compile_options(
        bloom_benchmark
        PRIVATE
        -O3
        -march=native
        -DNDEBUG
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

enable_testing()
add_executable(blocked_bloom_filter_test tests/blocked_bloom_filter_test.cpp)
target_link_libraries(blocked_bloom_filter_test PRIVATE blocked_bloom_filter)

if(MSVC)
    target_compile_options(blocked_bloom_filter_test PRIVATE /O2 /W4)
else()
    target_compile_options(
        blocked_bloom_filter_test
        PRIVATE
        -O2
        -march=native
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(NAME blocked_bloom_filter_test COMMAND blocked_bloom_filter_test)
