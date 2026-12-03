// judge.cuh -- everything except your code. DO NOT EDIT.
//
// What this file does for main.cu:
//   1. shared definitions: problem size, Inputs, workspace size
//   2. naive reference kernels (used to compute the correct answer)
//   3. harness_main(): prints the GPU, creates the inputs, runs the
//      reference and your run(), times both, and checks your result.
// You only need to read section 1 and, if you like, section 2.
// Do not call the naive_* functions or baseline_run() from your code.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

// ======================================================================
// 1. Shared definitions
// ======================================================================
// Problem size (fixed for everyone).
constexpr int N = 16384;  // rows
constexpr int D = 1024;   // columns

// Device pointers to the inputs.
//   X : N x D, row-major
//   W : D x D, row-major
//   b : D
struct Inputs {
    const float* X;
    const float* W;
    const float* b;
};

// Workspace you may use freely inside run(): 3*N*D + N floats.
constexpr size_t ND       = (size_t)N * D;
constexpr size_t WS_ELEMS = 3 * ND + N;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(err_));                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// ======================================================================
// 2. Naive reference implementation
// ======================================================================
// Stage 1: Y = X * W  (one thread per output element)
__global__ void naive_gemm(const float* X, const float* W, float* Y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < D) {
        float acc = 0.0f;
        for (int k = 0; k < D; ++k)
            acc += X[(size_t)row * D + k] * W[(size_t)k * D + col];
        Y[(size_t)row * D + col] = acc;
    }
}

// Stage 2: Z = Y * sigmoid(Y + b)  (b broadcast over rows)
__global__ void naive_gate(const float* Y, const float* b, float* Z) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);
        float y = Y[e];
        Z[e] = y / (1.0f + expf(-(y + b[j])));
    }
}

// Stage 3a: m[i] = max_j |Z[i][j]|  (one thread per row)
__global__ void naive_rowmax(const float* Z, float* m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float mx = 0.0f;
        for (int j = 0; j < D; ++j)
            mx = fmaxf(mx, fabsf(Z[(size_t)i * D + j]));
        m[i] = mx;
    }
}

// Stage 3b: R[i][j] = Z[i][j] / m[i]
__global__ void naive_rownorm(const float* Z, const float* m, float* R) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int i = (int)(e / D);
        R[e] = Z[e] / fmaxf(m[i], 1e-12f);
    }
}

// Stage 4: out[j] = R[0][j] + ... + R[N-1][j]  (one atomic per element)
__global__ void naive_colsum(const float* R, float* out) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);
        atomicAdd(&out[j], R[e]);
    }
}

// Runs stages 1-4. The final result (D floats) goes to `out`.
inline void baseline_run(const Inputs& in, float* out, float* ws) {
    float* Y = ws;
    float* Z = ws + ND;
    float* R = ws + 2 * ND;
    float* m = ws + 3 * ND;

    const int T = 256;
    const unsigned elem_blocks = (unsigned)((ND + T - 1) / T);
    const unsigned row_blocks  = (unsigned)((N + T - 1) / T);

    naive_gemm<<<dim3(D / 16, N / 16), dim3(16, 16)>>>(in.X, in.W, Y);
    naive_gate<<<elem_blocks, T>>>(Y, in.b, Z);
    naive_rowmax<<<row_blocks, T>>>(Z, m);
    naive_rownorm<<<elem_blocks, T>>>(Z, m, R);
    CUDA_CHECK(cudaMemsetAsync(out, 0, D * sizeof(float)));
    naive_colsum<<<elem_blocks, T>>>(R, out);
}

// ======================================================================
// 3. Harness: inputs, timing, correctness check
// ======================================================================
typedef void (*RunFn)(const Inputs& in, float* out, float* ws);

namespace harness {

const double kTolerance = 1e-3;  // max |yours - ref| / max |ref|

inline uint32_t lcg(uint32_t& s) { return s = s * 1664525u + 1013904223u; }
inline float uniform(uint32_t& s) { return (lcg(s) >> 8) * (2.0f / 16777216.0f) - 1.0f; }

inline void print_device() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        std::fprintf(stderr,
            "No usable NVIDIA GPU found (%s).\n"
            "Check that the NVIDIA driver is installed and new enough for your CUDA toolkit.\n",
            cudaGetErrorString(err));
        std::exit(1);
    }
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    std::printf("GPU     : %s (sm_%d%d, %d SMs, %.1f GB)\n", p.name, p.major, p.minor,
                p.multiProcessorCount, p.totalGlobalMem / 1073741824.0);
    std::printf("CUDA    : driver %d.%d, runtime %d.%d\n", drv / 1000, (drv % 100) / 10,
                rt / 1000, (rt % 100) / 10);
}

struct Buffers {
    float *X, *W, *b, *ref, *out, *ws;
    Inputs in;
};

inline Buffers setup() {
    size_t need = (ND + (size_t)D * D + D + D + D + WS_ELEMS) * sizeof(float);
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (free_b < need) {
        std::fprintf(stderr, "Not enough GPU memory: need %.0f MB, free %.0f MB.\n",
                     need / 1048576.0, free_b / 1048576.0);
        std::exit(1);
    }

    // Fixed-seed inputs: everyone gets the same data.
    uint32_t s = 12345u;
    std::vector<float> hX(ND), hW((size_t)D * D), hb(D);
    for (auto& v : hX) v = uniform(s);
    for (auto& v : hW) v = uniform(s);
    for (auto& v : hb) v = uniform(s);

    Buffers B;
    CUDA_CHECK(cudaMalloc(&B.X, ND * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.W, (size_t)D * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.b, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.ref, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.out, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.ws, WS_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(B.X, hX.data(), ND * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.W, hW.data(), (size_t)D * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.b, hb.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    B.in = Inputs{B.X, B.W, B.b};
    return B;
}

inline void teardown(Buffers& B) {
    cudaFree(B.X); cudaFree(B.W); cudaFree(B.b);
    cudaFree(B.ref); cudaFree(B.out); cudaFree(B.ws);
}

inline void sync_or_die(const char* who) {
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", who, cudaGetErrorString(err));
        std::exit(1);
    }
}

// End-to-end time in ms: from calling f() until ALL work on the GPU has
// finished (every stream), including launch overhead and gaps between
// kernels. Median over `reps` runs, after `warmup` runs.
template <typename F>
float median_ms(F f, const char* who, int warmup = 2, int reps = 10) {
    for (int r = 0; r < warmup; ++r) f();
    sync_or_die(who);
    std::vector<float> t;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        sync_or_die(who);  // cudaDeviceSynchronize(): waits for all streams
        auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}  // namespace harness

// Entry point used by main.cu.
inline int harness_main(RunFn run) {
    using namespace harness;
    print_device();

    Buffers B = setup();
    std::vector<float> ref(D), got(D);

    // Reference result and timing.
    baseline_run(B.in, B.ref, B.ws);
    sync_or_die("baseline");
    CUDA_CHECK(cudaMemcpy(ref.data(), B.ref, D * sizeof(float), cudaMemcpyDeviceToHost));
    float t_base = median_ms([&] { baseline_run(B.in, B.ref, B.ws); }, "baseline");

    // Your timing. Workspace is poisoned so you cannot reuse baseline data.
    CUDA_CHECK(cudaMemset(B.ws, 0xFF, WS_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaDeviceSynchronize());  // finish before run(), whatever stream it uses
    float t_you = median_ms([&] { run(B.in, B.out, B.ws); }, "your run()");

    // Your result, from a fresh call with poisoned output and workspace.
    CUDA_CHECK(cudaMemset(B.ws, 0xFF, WS_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMemset(B.out, 0xFF, D * sizeof(float)));
    CUDA_CHECK(cudaDeviceSynchronize());
    run(B.in, B.out, B.ws);
    sync_or_die("your run()");
    CUDA_CHECK(cudaMemcpy(got.data(), B.out, D * sizeof(float), cudaMemcpyDeviceToHost));

    double max_ref = 0.0, max_err = 0.0;
    bool bad = false;
    for (int j = 0; j < D; ++j) {
        double d = std::fabs((double)got[j] - (double)ref[j]);
        if (!(d == d) || std::isinf(d)) bad = true;
        max_err = std::max(max_err, d);
        max_ref = std::max(max_ref, std::fabs((double)ref[j]));
    }
    double rel = bad ? INFINITY : max_err / std::max(max_ref, 1e-20);
    bool pass = !bad && rel <= kTolerance;

    std::printf("baseline: %9.3f ms\n", t_base);
    std::printf("yours   : %9.3f ms  (%.2fx)\n", t_you, t_base / t_you);
    std::printf("check   : %s  (max rel err %.2e, tolerance %.0e)\n", pass ? "PASS" : "FAIL", rel,
                kTolerance);

    teardown(B);
    return pass ? 0 : 1;
}
