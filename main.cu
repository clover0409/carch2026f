// Computer Architecture 2026 Fall - FP32 GPU pipeline optimization.
// Sources: course starter/tutorial https://github.com/hyuaisl/carch2026f
// NVIDIA CUDA C++ Programming Guide: shared memory and warp shuffle intrinsics.
// https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/
// NVIDIA CUDA C++ Best Practices Guide: data reuse and register allocation.
// https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
// AI assistance: OpenAI Codex, implementation and experiment automation,
// 2026-12-05. No external compute libraries or reduced precision arithmetic.
#include "judge.cuh"

namespace optimized {
constexpr int BM = 128, BN = 128, BK = 16;
constexpr int TM = 16, TN = 8;
constexpr int Threads = 128;
constexpr int Rows = 16;
constexpr int Parts = N / Rows;
static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0 && N % Rows == 0,
              "This implementation targets the fixed assignment dimensions");

struct GemmFragment { float a[TM], b[TN]; };

__device__ __forceinline__ GemmFragment load_gemm_fragment(
    const float* A, const float* B, int k, int tr, int tc) {
    const int mask = (k >> 2) * 8;
    GemmFragment f;
    #pragma unroll
    for (int i = 0; i < TM; i += 4) {
        const int row = (tr + i / 4 * 16) ^ mask;
        const float4 v = *reinterpret_cast<const float4*>(A + k * BM + row);
        f.a[i] = v.x; f.a[i + 1] = v.y; f.a[i + 2] = v.z; f.a[i + 3] = v.w;
    }
    #pragma unroll
    for (int j = 0; j < TN; j += 4) {
        const float4 v = *reinterpret_cast<const float4*>(B + k * BN + tc + j / 4 * 32);
        f.b[j] = v.x; f.b[j + 1] = v.y; f.b[j + 2] = v.z; f.b[j + 3] = v.w;
    }
    return f;
}

// Traverse independent outputs by column to reuse each B value across 16 rows.
__device__ __forceinline__ void update_gemm(float (&acc)[TN][TM], const GemmFragment& f) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) acc[j][i] = fmaf(f.a[i], f.b[j], acc[j][i]);
    }
}

// Four warps cover a 128x128 output tile, with 16x8 outputs per thread.
// The larger register tile increases reuse of each shared-memory B fragment.
// Float4 accesses coalesce and A is
// transposed and XOR-swizzled in shared memory. The swizzle spreads the
// transposed stores over all 32 banks while preserving float4 alignment.
// Two register fragments overlap the shared reads for k+1 with the FP32 FMAs
// for k. Two resident blocks allow the larger fragments without spilling.
__global__ __launch_bounds__(Threads, 2) void matmul(const float* __restrict__ X,
                        const float* __restrict__ W,
                        float* __restrict__ Y) {
    __shared__ __align__(16) float A[BK][BM];
    __shared__ __align__(16) float B[BK][BN];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tr = (warp / (BN / (TN * 8))) * (TM * 4) + (lane / 8) * 4;
    const int tc = (warp % (BN / (TN * 8))) * (TN * 8) + (lane % 8) * 4;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TN][TM] = {};
    for (int base = 0; base < D; base += BK) {
        #pragma unroll
        for (int q = tid; q < BM * BK / 4; q += Threads) {
            int ar = q / (BK / 4), ak = q % (BK / 4) * 4;
            int physical_row = ar ^ ((ak >> 2) * 8);
            float4 v = *reinterpret_cast<const float4*>(X + (row0 + ar) * D + base + ak);
            A[ak][physical_row] = v.x; A[ak + 1][physical_row] = v.y;
            A[ak + 2][physical_row] = v.z; A[ak + 3][physical_row] = v.w;
        }
        #pragma unroll
        for (int q = tid; q < BK * BN / 4; q += Threads) {
            int bk = q / (BN / 4), bc = q % (BN / 4) * 4;
            float4 v = *reinterpret_cast<const float4*>(W + (base + bk) * D + col0 + bc);
            *reinterpret_cast<float4*>(&B[bk][bc]) = v;
        }
        __syncthreads();
        GemmFragment current = load_gemm_fragment(&A[0][0], &B[0][0], 0, tr, tc);
        #pragma unroll 15
        for (int k = 0; k < BK - 1; ++k) {
            const GemmFragment next = load_gemm_fragment(&A[0][0], &B[0][0], k + 1, tr, tc);
            update_gemm(acc, current);
            current = next;
        }
        update_gemm(acc, current);
        // All readers finish before the next tile overwrites shared storage.
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int row = row0 + tr + i / 4 * 16 + i % 4;
            int col = col0 + tc + j / 4 * 32;
            float4 v;
            v.x = acc[j][i]; v.y = acc[j + 1][i];
            v.z = acc[j + 2][i]; v.w = acc[j + 3][i];
            *reinterpret_cast<float4*>(Y + row * D + col) = v;
        }
    }
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    return v;
}

// A block processes 16 whole rows. Gated values stay in registers until the
// row maximum is known. Normalize and accumulate columns immediately, without
// materializing Z or R. Every block writes its own complete partial vector.
__global__ void gate_normalize_sum(const float* __restrict__ Y,
                                    const float* __restrict__ bias,
                                    float* __restrict__ partials) {
    __shared__ float maxima[8];
    __shared__ float row_denominator;
    const int t = threadIdx.x;
    float sums[4] = {};
    const float4 bias4 = *reinterpret_cast<const float4*>(bias + t * 4);
    const float b[4] = {bias4.x, bias4.y, bias4.z, bias4.w};
    for (int row = blockIdx.x * Rows; row < (blockIdx.x + 1) * Rows; ++row) {
        const float4 input4 = *reinterpret_cast<const float4*>(Y + row * D + t * 4);
        const float input[4] = {input4.x, input4.y, input4.z, input4.w};
        float values[4], mx = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float y = input[q];
            values[q] = y / (1.0f + expf(-(y + b[q])));
            mx = fmaxf(mx, fabsf(values[q]));
        }
        mx = warp_max(mx);
        if ((t & 31) == 0) maxima[t >> 5] = mx;
        __syncthreads();
        if (t < 32) {
            mx = warp_max(t < 8 ? maxima[t] : 0.0f);
            if (t == 0) row_denominator = fmaxf(mx, 1e-12f);
        }
        __syncthreads();
        // Reuse a rounded FP32 reciprocal for four normalizations.
        const float inverse = 1.0f / row_denominator;
        #pragma unroll
        for (int q = 0; q < 4; ++q) sums[q] += values[q] * inverse;
        // The next row writes only maxima[] before its first barrier. That
        // barrier ensures all threads consumed this denominator before warp 0
        // replaces it. Keeping the denominator separate avoids a third barrier.
    }
    float4 result;
    result.x = sums[0]; result.y = sums[1]; result.z = sums[2]; result.w = sums[3];
    *reinterpret_cast<float4*>(partials + blockIdx.x * D + t * 4) = result;
}

// Fixed accumulation order, no atomics, and direct assignment to every output.
__global__ void finish_columns(const float* __restrict__ partials, float* out) {
    __shared__ float warp_sums[8][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + lane;
    float sum = 0.0f;
    #pragma unroll 8
    for (int p = warp; p < Parts; p += 8) sum += partials[p * D + col];
    warp_sums[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += warp_sums[w][lane];
        out[col] = sum;
    }
}
} // namespace optimized

void run(const Inputs& in, float* out, float* ws) {
    // 64 MiB Y plus 4 MiB partial sums, within the supplied workspace.
    // All required values are produced afresh on every call, including after
    // the harness poisons ws and out. No allocations or host synchronization.
    float* Y = ws;
    float* partials = ws + ND;
    optimized::matmul<<<dim3(D / optimized::BN, N / optimized::BM), optimized::Threads>>>(in.X, in.W, Y);
    optimized::gate_normalize_sum<<<optimized::Parts, 256>>>(Y, in.b, partials);
    optimized::finish_columns<<<D / 32, 256>>>(partials, out);
}

int main() { return harness_main(run); }
