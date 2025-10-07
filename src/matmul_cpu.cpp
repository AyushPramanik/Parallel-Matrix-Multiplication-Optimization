#include "matmul_cpu.h"
#include <algorithm>
#include <cstring>

// row-major indexing: A[i*N + j]
inline size_t idx(size_t i, size_t j, size_t N) { return i * N + j; }

void matmul_cpu_naive(const Matrix &A, const Matrix &B, Matrix &C, size_t N) {
    size_t NN = N * N;
    C.assign(NN, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        for (size_t k = 0; k < N; ++k) {
            float a = A[idx(i, k, N)];
            for (size_t j = 0; j < N; ++j) {
                C[idx(i, j, N)] += a * B[idx(k, j, N)];
            }
        }
    }
}

void matmul_cpu_blocked(const Matrix &A, const Matrix &B, Matrix &C, size_t N, size_t Bsize) {
    size_t NN = N * N;
    C.assign(NN, 0.0f);
    size_t bs = Bsize;
    for (size_t ii = 0; ii < N; ii += bs) {
        for (size_t kk = 0; kk < N; kk += bs) {
            for (size_t jj = 0; jj < N; jj += bs) {
                size_t i_max = std::min(ii + bs, N);
                size_t k_max = std::min(kk + bs, N);
                size_t j_max = std::min(jj + bs, N);
                for (size_t i = ii; i < i_max; ++i) {
                    for (size_t k = kk; k < k_max; ++k) {
                        float a = A[idx(i, k, N)];
                        for (size_t j = jj; j < j_max; ++j) {
                            C[idx(i, j, N)] += a * B[idx(k, j, N)];
                        }
                    }
                }
            }
        }
    }
}
