#include <iostream>
#include <iomanip>
#include <chrono>
#include "utils.h"
#include "matmul_cpu.h"

// CUDA wrappers declared in matmul_cuda.cu
void matmul_cuda_naive(const Matrix &hA, const Matrix &hB, Matrix &hC, size_t N, dim3 block);
void matmul_cuda_tiled(const Matrix &hA, const Matrix &hB, Matrix &hC, size_t N, int tile_size);

int main(int argc, char **argv) {
    size_t N = 1024;
    int repeats = 1;
    if (argc >= 2) N = std::stoul(argv[1]);
    if (argc >= 3) repeats = std::stoi(argv[2]);

    std::cout << "Matrix size: " << N << " x " << N << "\n";
    std::cout << "Repeats: " << repeats << "\n\n";

    Matrix A, B;
    random_fill(A, N);
    random_fill(B, N);

    // CPU naive
    Matrix C_cpu_naive;
    double t0 = seconds_now();
    for (int r = 0; r < repeats; ++r) {
        matmul_cpu_naive(A, B, C_cpu_naive, N);
    }
    double t1 = seconds_now();
    double t_cpu_naive = (t1 - t0) / repeats;
    double gflops_cpu_naive = gflops(N, t_cpu_naive);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "CPU naive time (s): " << t_cpu_naive << "  GFLOPS: " << gflops_cpu_naive << "\n";

    // CPU blocked
    Matrix C_cpu_block;
    size_t block_size = 32;
    t0 = seconds_now();
    for (int r = 0; r < repeats; ++r) {
        matmul_cpu_blocked(A, B, C_cpu_block, N, block_size);
    }
    t1 = seconds_now();
    double t_cpu_block = (t1 - t0) / repeats;
    double gflops_cpu_block = gflops(N, t_cpu_block);
    std::cout << "CPU blocked (bs=" << block_size << ") time (s): " << t_cpu_block << "  GFLOPS: " << gflops_cpu_block << "\n";

    // CUDA naive
    Matrix C_cuda_naive;
    try {
        t0 = seconds_now();
        for (int r = 0; r < repeats; ++r) {
            dim3 block(16,16);
            matmul_cuda_naive(A, B, C_cuda_naive, N, block);
        }
        t1 = seconds_now();
        double t_cuda_naive = (t1 - t0) / repeats;
        double gflops_cuda_naive = gflops(N, t_cuda_naive);
        std::cout << "CUDA naive time (s): " << t_cuda_naive << "  GFLOPS: " << gflops_cuda_naive << "\n";
        bool ok = nearly_equal(C_cpu_naive, C_cuda_naive, N, 1e-2f);
        std::cout << "CUDA naive correctness vs CPU naive: " << (ok ? "PASS" : "FAIL") << "\n";
    } catch (...) {
        std::cout << "CUDA naive run failed (no device?). Skipping.\n";
    }

    // CUDA tiled
    Matrix C_cuda_tiled;
    try {
        int tile = 16;
        t0 = seconds_now();
        for (int r = 0; r < repeats; ++r) {
            matmul_cuda_tiled(A, B, C_cuda_tiled, N, tile);
        }
        t1 = seconds_now();
        double t_cuda_tiled = (t1 - t0) / repeats;
        double gflops_cuda_tiled = gflops(N, t_cuda_tiled);
        std::cout << "CUDA tiled (tile=" << 16 << ") time (s): " << t_cuda_tiled << "  GFLOPS: " << gflops_cuda_tiled << "\n";
        bool ok2 = nearly_equal(C_cpu_naive, C_cuda_tiled, N, 1e-2f);
        std::cout << "CUDA tiled correctness vs CPU naive: " << (ok2 ? "PASS" : "FAIL") << "\n";
    } catch (...) {
        std::cout << "CUDA tiled run failed. Skipping.\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
