cmake_minimum_required(VERSION 3.20)
project(fastlex VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(FASTLEX_NATIVE "Build with -march=native when available" ON)
option(FASTLEX_BUILD_TESTS "Build C++ tests" ON)
option(FASTLEX_BUILD_BENCH "Build C++ benchmark" ON)

add_library(fastlex_static STATIC
  src/scanner.cpp
  src/utf8.cpp
)
target_include_directories(fastlex_static PUBLIC include PRIVATE src)

add_library(fastlex_shared SHARED
  src/scanner.cpp
  src/utf8.cpp
  src/c_api.cpp
)
target_include_directories(fastlex_shared PUBLIC include PRIVATE src)
target_compile_definitions(fastlex_shared PRIVATE FASTLEX_BUILD_DLL)
set_target_properties(fastlex_shared PROPERTIES OUTPUT_NAME fastlex)

if(MSVC)
  target_compile_options(fastlex_static PRIVATE /O2 /DNDEBUG)
  target_compile_options(fastlex_shared PRIVATE /O2 /DNDEBUG)
else()
  target_compile_options(fastlex_static PRIVATE -O3 -DNDEBUG)
  target_compile_options(fastlex_shared PRIVATE -O3 -DNDEBUG)
endif()

if(FASTLEX_NATIVE AND NOT MSVC)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" FASTLEX_HAS_MARCH_NATIVE)
  if(FASTLEX_HAS_MARCH_NATIVE)
    target_compile_options(fastlex_static PRIVATE -march=native)
    target_compile_options(fastlex_shared PRIVATE -march=native)
  endif()
endif()

if(FASTLEX_BUILD_TESTS)
  enable_testing()
  add_executable(fastlex_test tests/test_fastlex.cpp)
  target_link_libraries(fastlex_test PRIVATE fastlex_static)
  add_test(NAME fastlex_test COMMAND fastlex_test)
  add_executable(fastlex_c_api_test tests/test_c_api.cpp)
  target_link_libraries(fastlex_c_api_test PRIVATE fastlex_shared)
  add_test(NAME fastlex_c_api_test COMMAND fastlex_c_api_test)
endif()

if(FASTLEX_BUILD_BENCH)
  add_executable(fastlex_bench bench/bench_fastlex.cpp)
  target_link_libraries(fastlex_bench PRIVATE fastlex_static)
endif()
