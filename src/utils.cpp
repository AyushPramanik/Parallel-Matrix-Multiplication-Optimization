#include "utils.h"
#include <random>
#include <cmath>

double seconds_now() {
    using namespace std::chrono;
    return duration<double>(high_resolution_clock::now().time_since_epoch()).count();
}

void random_fill(Matrix &A, size_t N, float low, float high) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(low, high);
    size_t total = N * N;
    A.resize(total);
    for (size_t i = 0; i < total; ++i) A[i] = dist(rng);
}

bool nearly_equal(const Matrix &A, const Matrix &B, size_t N, float eps) {
    size_t total = N * N;
    for (size_t i = 0; i < total; ++i) {
        float a = A[i], b = B[i];
        if (std::fabs(a - b) > eps) {
            return false;
        }
    }
    return true;
}

double gflops(size_t N, double seconds) {
    // 2*N^3 floating point ops for matrix multiply
    double ops = 2.0 * double(N) * double(N) * double(N);
    return (ops / 1e9) / seconds;
}
