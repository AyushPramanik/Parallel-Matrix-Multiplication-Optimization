#include <cuda_runtime.h>
#include <iostream>
#include <cassert>
#include "matmul_cpu.h"
#include "utils.h"

inline void checkCuda(cudaError_t e, const char *msg = "") {
    if (e != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " : " << cudaGetErrorString(e) << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

// Index helpers (row-major)
__device__ inline size_t d_idx(size_t i, size_t j, size_t N) { return i * N + j; }

// ------------------ CUDA naive kernel ------------------
__global__ void matmul_cuda_naive_kernel(const float *A, const float *B, float *C, size_t N) {
    // 2D grid/block
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (size_t k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

void matmul_cuda_naive(const Matrix &hA, const Matrix &hB, Matrix &hC, size_t N, dim3 block={16,16}) {
    size_t bytes = N * N * sizeof(float);
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    checkCuda(cudaMalloc(&dA, bytes), "cudaMalloc dA");
    checkCuda(cudaMalloc(&dB, bytes), "cudaMalloc dB");
    checkCuda(cudaMalloc(&dC, bytes), "cudaMalloc dC");

    checkCuda(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice), "memcpy H2D A");
    checkCuda(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice), "memcpy H2D B");
    checkCuda(cudaMemset(dC, 0, bytes), "memset dC");

    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    matmul_cuda_naive_kernel<<<grid, block>>>(dA, dB, dC, N);
    checkCuda(cudaGetLastError(), "kernel launch naive");
    checkCuda(cudaDeviceSynchronize(), "device sync naive");

    hC.resize(N * N);
    checkCuda(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost), "memcpy D2H C");

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

// ------------------ CUDA tiled (shared memory) kernel ------------------
// tile size must match blockDim.x and blockDim.y
template <int TILE_SIZE>
__global__ void matmul_cuda_tiled_kernel(const float *A, const float *B, float *C, size_t N) {
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    unsigned int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;
    for (unsigned int t = 0; t < (N + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        unsigned int aRow = row;
        unsigned int aCol = t * TILE_SIZE + threadIdx.x;
        unsigned int bRow = t * TILE_SIZE + threadIdx.y;
        unsigned int bCol = col;

        // load tiles with boundary checks
        if (aRow < N && aCol < N) sA[threadIdx.y][threadIdx.x] = A[aRow * N + aCol];
        else sA[threadIdx.y][threadIdx.x] = 0.0f;

        if (bRow < N && bCol < N) sB[threadIdx.y][threadIdx.x] = B[bRow * N + bCol];
        else sB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // compute on tile
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

void matmul_cuda_tiled(const Matrix &hA, const Matrix &hB, Matrix &hC, size_t N, int tile_size = 16) {
    size_t bytes = N * N * sizeof(float);
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    checkCuda(cudaMalloc(&dA, bytes), "cudaMalloc dA");
    checkCuda(cudaMalloc(&dB, bytes), "cudaMalloc dB");
    checkCuda(cudaMalloc(&dC, bytes), "cudaMalloc dC");

    checkCuda(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice), "memcpy H2D A");
    checkCuda(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice), "memcpy H2D B");
    checkCuda(cudaMemset(dC, 0, bytes), "memset dC");

    dim3 block(tile_size, tile_size);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    // instantiate proper kernel for common tile sizes
    if (tile_size == 8) {
        matmul_cuda_tiled_kernel<8><<<grid, block>>>(dA, dB, dC, N);
    } else if (tile_size == 16) {
        matmul_cuda_tiled_kernel<16><<<grid, block>>>(dA, dB, dC, N);
    } else if (tile_size == 32) {
        matmul_cuda_tiled_kernel<32><<<grid, block>>>(dA, dB, dC, N);
    } else {
        // fallback: launch with 16 but TILE_SIZE param must be const; default to 16
        matmul_cuda_tiled_kernel<16><<<grid, block>>>(dA, dB, dC, N);
    }
    checkCuda(cudaGetLastError(), "kernel launch tiled");
    checkCuda(cudaDeviceSynchronize(), "device sync tiled");

    hC.resize(N * N);
    checkCuda(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost), "memcpy D2H C");

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
