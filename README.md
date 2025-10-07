# Parallel Matrix Multiplication & Optimization (C++ / CUDA)

## Overview
This project demonstrates:
- CPU naive matrix multiply (O(n^3))
- CPU blocked (cache-friendly) multiply
- CUDA naive kernel
- CUDA tiled kernel using shared memory (optimized)

It measures runtime, validates correctness, and computes GFLOPS.

## Requirements
- Linux (or Windows with CUDA + appropriate toolchain)
- CUDA toolkit (nvcc) and driver installed
- CMake >= 3.18
- A CUDA-capable GPU for CUDA runs

## Build
```bash
mkdir build
cd build
cmake ..
cmake --build . --config Release
