cmake_minimum_required(VERSION 3.18)
project(parallel-matmul LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compiler flags (optional)
if (MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

# build executable from sources
add_executable(matmul
  src/main.cpp
  src/matmul_cpu.cpp
  src/matmul_cuda.cu
  src/utils.cpp
)

# Ensure CUDA is compiled with reasonable flags
if (DEFINED CMAKE_CUDA_STANDARD)
  set_target_properties(matmul PROPERTIES CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED ON)
endif()

# Link libraries (none required explicitly)
target_compile_features(matmul PRIVATE cxx_std_17)
