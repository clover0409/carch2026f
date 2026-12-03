// ===========================================================================
// main.cu -- 여러분이 수정하는 유일한 파일 / the only file you edit
// ===========================================================================
//
// [한국어]
// 이 파일은 파이프라인 전체(단계 1~4)를 계산합니다.
// 처음 상태는 이미 정답을 내는 naive 구현입니다.
// 목표: 결과를 바꾸지 않고, 여러분의 GPU에서 더 빠르게 만드는 것.
//
// 입력 (GPU 메모리, row-major, FP32)
//   X : N x D  (16384 x 1024)
//   W : D x D  (1024 x 1024)
//   b : D      (1024)
//
// 단계
//   1. 행렬 곱    Y[i][j] = X[i][0]*W[0][j] + ... + X[i][D-1]*W[D-1][j]   (N x D)
//   2. 게이트     Z[i][j] = Y[i][j] * sigmoid(Y[i][j] + b[j])              (N x D)
//                 sigmoid(x) = 1 / (1 + e^(-x))  -> 항상 0과 1 사이
//   3. 행 정규화  R[i][j] = Z[i][j] / max_k |Z[i][k]|                      (N x D)
//                 (각 행을 그 행의 절댓값 최댓값으로 나눔 -> -1 ~ 1)
//   4. 열 합      out[j]  = R[0][j] + R[1][j] + ... + R[N-1][j]            (D)
//
// run()에 대한 약속
//   - 최종 결과 out(D개)만 검사합니다. Y, Z, R은 검사하지 않습니다.
//   - out과 ws는 매 호출 전에 쓰레기 값으로 채워집니다. 필요한 값은
//     run() 안에서 직접 써야 합니다 (예: 합을 구하기 전에 out을 0으로).
//   - ws: 자유롭게 쓸 수 있는 작업 공간 (3*N*D + N 개의 float).
//   - 시간은 run() 호출부터 GPU 작업이 모두 끝날 때까지(end-to-end) 잽니다.
//     커널 사이의 빈 시간도 포함됩니다.
//
// 규칙
//   - 이 파일만 수정합니다. judge.cuh는 수정하지 않습니다.
//   - 직접 작성한 CUDA 커널만 사용합니다 (cuBLAS, CUTLASS, CUB, Thrust 등 금지).
//   - judge.cuh의 naive_* 함수와 baseline_run()을 호출하지 않습니다.
//   - 모든 계산은 FP32로 합니다.
//
// 디버깅 팁
//   결과가 FAIL이면, 의심되는 단계만 처음의 naive 코드로 되돌려 보세요.
//   (원래 코드는 judge.cuh의 2번 구역에 그대로 있습니다.)
//   그러면 어느 단계에서 틀렸는지 좁혀 갈 수 있습니다.
//
// [English]
// This file computes the whole pipeline (stages 1-4) above.
// It starts as a naive implementation that already produces the right answer.
// Goal: make it faster on your GPU without changing the result.
//   - Only the final out (D values) is checked; Y, Z and R are not.
//   - out and ws are filled with garbage before every call; write everything
//     you need inside run() (e.g. zero out before summing into it).
//   - ws is free scratch space: 3*N*D + N floats.
//   - Time is end-to-end: from calling run() until all GPU work has finished.
//   - Edit only this file. No libraries. Do not call naive_* or baseline_run().
//     FP32 only.
//   - If you get FAIL, put the naive code back for the stage you suspect
//     (it is in section 2 of judge.cuh) to find which stage is wrong.
//
// Build & run:  nvcc -O3 -arch=native -lineinfo -o main main.cu && ./main
// ===========================================================================
#include "judge.cuh"

// ---------------------------------------------------------------------------
// 단계 1: 행렬 곱 / Stage 1: matrix multiply      Y = X * W
// 출력 원소 하나당 스레드 하나. 각 스레드가 X의 한 행과 W의 한 열을
// global memory에서 직접 읽어 1024번 곱하고 더합니다.
// One thread per output element; each reads a row of X and a column of W.
// ---------------------------------------------------------------------------
__global__ void gemm_kernel(const float* X, const float* W, float* Y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < D) {
        float acc = 0.0f;
        for (int k = 0; k < D; ++k)
            acc += X[(size_t)row * D + k] * W[(size_t)k * D + col];
        Y[(size_t)row * D + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// 단계 2: 게이트 / Stage 2: gate      Z = Y * sigmoid(Y + b)
// 원소 하나당 스레드 하나. 원소마다 독립적인 계산입니다.
// y / (1 + e^-(y+b)) 는 y * sigmoid(y + b) 와 같습니다.
// One thread per element; every element is independent.
// ---------------------------------------------------------------------------
__global__ void gate_kernel(const float* Y, const float* b, float* Z) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);  // 열 번호 / column index
        float y = Y[e];
        Z[e] = y / (1.0f + expf(-(y + b[j])));
    }
}

// ---------------------------------------------------------------------------
// 단계 3-1: 행별 최댓값 / Stage 3a: row maximum      m[i] = max_j |Z[i][j]|
// 행 하나당 스레드 하나. 각 스레드가 자기 행의 1024개 값을 순서대로 훑습니다.
// One thread per row; each walks its 1024 values in order.
// ---------------------------------------------------------------------------
__global__ void rowmax_kernel(const float* Z, float* m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float mx = 0.0f;
        for (int j = 0; j < D; ++j)
            mx = fmaxf(mx, fabsf(Z[(size_t)i * D + j]));
        m[i] = mx;
    }
}

// ---------------------------------------------------------------------------
// 단계 3-2: 행 정규화 / Stage 3b: normalize      R[i][j] = Z[i][j] / m[i]
// 원소 하나당 스레드 하나. 행 전체가 0인 경우를 대비해 1e-12보다 작게 나누지 않습니다.
// One thread per element; never divides by less than 1e-12.
// ---------------------------------------------------------------------------
__global__ void rownorm_kernel(const float* Z, const float* m, float* R) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int i = (int)(e / D);  // 행 번호 / row index
        R[e] = Z[e] / fmaxf(m[i], 1e-12f);
    }
}

// ---------------------------------------------------------------------------
// 단계 4: 열 합 / Stage 4: column sum      out[j] = R[0][j] + ... + R[N-1][j]
// 원소 하나당 스레드 하나가 atomicAdd로 자기 열의 합에 더합니다.
// out은 미리 0으로 초기화되어 있어야 합니다 (run()에서 처리).
// One thread per element adds into its column with atomicAdd;
// out must be zeroed first (done in run()).
// ---------------------------------------------------------------------------
__global__ void colsum_kernel(const float* R, float* out) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ND) {
        int j = (int)(e % D);
        atomicAdd(&out[j], R[e]);
    }
}

// ---------------------------------------------------------------------------
// run(): 하니스가 호출하는 함수. 단계 1~4를 계산해 out(D개)에 씁니다.
// Called by the harness. Computes stages 1-4 and writes out (D floats).
// ---------------------------------------------------------------------------
void run(const Inputs& in, float* out, float* ws) {
    const int T = 256;                                            // 블록당 스레드 / threads per block
    const unsigned elem_blocks = (unsigned)((ND + T - 1) / T);    // 원소당 스레드 하나 / one per element
    const unsigned row_blocks  = (unsigned)((N + T - 1) / T);     // 행당 스레드 하나 / one per row

    // 작업 공간 배치 / workspace layout
    float* Y = ws;           // N x D
    float* Z = ws + ND;      // N x D
    float* R = ws + 2 * ND;  // N x D
    float* m = ws + 3 * ND;  // N  (행별 최댓값 / row maxima)

    // 단계 1 / stage 1: 16 x 16 스레드 블록이 Y의 16 x 16 조각을 맡음
    gemm_kernel<<<dim3(D / 16, N / 16), dim3(16, 16)>>>(in.X, in.W, Y);

    // 단계 2 / stage 2
    gate_kernel<<<elem_blocks, T>>>(Y, in.b, Z);

    // 단계 3 / stage 3: 최댓값을 모두 구한 뒤에 나누기 시작
    rowmax_kernel<<<row_blocks, T>>>(Z, m);
    rownorm_kernel<<<elem_blocks, T>>>(Z, m, R);

    // 단계 4 / stage 4: out은 쓰레기 값으로 시작하므로 먼저 0으로
    cudaMemsetAsync(out, 0, D * sizeof(float));
    colsum_kernel<<<elem_blocks, T>>>(R, out);
}

int main() { return harness_main(run); }
