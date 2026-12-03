# GPU Kernel Optimization

26-2 Computer Architecture · Final Project

## 1. Overview

The workload is a made-up computation pipeline created for this assignment. It does not exist in any real AI model, but it chains together the kinds of operations found in real workloads: compute-bound work, memory-bound work, a row-wise reduction and a column-wise reduction, in 4 stages.

Each team (5 members) starts from the given naive CUDA implementation and makes the pipeline as fast as possible **on the team's own GPU**. Teams use different GPUs, so the best implementation may differ between teams.

Evaluation is based on the **final presentation** and a **personal report**. Details will be announced separately.

## 2. The pipeline

Inputs:

| Name | Size | Description |
|---|---|---|
| `X` | N × D | input matrix (row-major) |
| `W` | D × D | weight matrix (row-major) |
| `b` | D | bias vector |

The size is fixed: **N = 16384, D = 1024**, all values **FP32**.

| Stage | Operation | Result |
|---|---|---|
| 1 | `Y = X · W` | Y (N × D) |
| 2 | `Z = Y ⊙ sigmoid(Y + b)` (b broadcast over rows) | Z (N × D) |
| 3 | `R[i][j] = Z[i][j] / max_k \|Z[i][k]\|` (normalize each row by its max) | R (N × D) |
| 4 | `out[j] = R[0][j] + … + R[N−1][j]` (column sums) | out (D) |

Each stage is explained in detail in the comments of [`main.cu`](main.cu).

## 3. How it works

- [`main.cu`](main.cu) already contains **naive code that passes the check**. Your job is to make it faster.
- **The only pass condition is correctness.** The final result `out` passes when its error against the reference is within tolerance (max error / max absolute value ≤ 1e-3).
- The intermediate results Y, Z and R are not checked. Any number of kernels and any way of storing intermediate results is fine.
- Run time is end-to-end: from the call to `run()` until all work on the GPU has finished, including gaps between kernels.

## 4. Files

```
main.cu        <- you edit this (starts with naive code; comments explain each stage)
judge.cuh      inputs, reference answer, timing, correctness check (do not edit)
```

The core of `main.cu` is one function:

```cpp
void run(const Inputs& in, float* out, float* ws);
```

- `in`: the inputs in GPU memory (`X`, `W`, `b`)
- `out`: where the final result goes (D floats)
- `ws`: a preallocated GPU buffer for intermediate results such as Y, Z, R and the row maxima (`3·N·D + N` floats)
- `out` and `ws` are filled with garbage before the call that is checked, so everything you need must be written inside `run()`.

## 5. Build and run

Requirements: an NVIDIA GPU (GTX 10 series or newer) with at least 300 MB of free memory, the NVIDIA driver, and CUDA Toolkit 11.6 or newer (GTX 10 series: CUDA 12.x, since CUDA 13 drops it), plus Visual Studio Build Tools on Windows. Setup is covered in class.

Linux / WSL2:

```sh
nvcc -O3 -arch=native -lineinfo -o main main.cu
./main
```

Windows (from the "x64 Native Tools Command Prompt for VS"):

```bat
nvcc -O3 -arch=native -lineinfo -Xcompiler /wd4819 -o main.exe main.cu
main.exe
```

- The GPU information is printed first, so the first run doubles as the environment check.

Example output:

```
GPU     : NVIDIA GeForce RTX 5060 (sm_120, 30 SMs, 8.0 GB)
CUDA    : driver 13.3, runtime 13.3
baseline:    28.407 ms
yours   :     6.120 ms  (4.64x)
check   : PASS  (max rel err 2.27e-07, tolerance 1e-03)
```

## 6. Rules

1. Edit only `main.cu`. Do not edit `judge.cuh`.
2. Use only CUDA kernels you write yourselves. No library calls: cuBLAS, CUTLASS, cuDNN, Thrust, CUB, etc.
3. Do not call the reference functions in `judge.cuh` (`naive_*`, `baseline_run`). Reading the code is fine.
4. All computation in FP32 (no TF32, FP16 or other lower precision).
5. Cite everything you used: blogs, papers, code, and AI tools.

## 7. Optimization approaches

This section only points the way; the implementation is up to you. Check for PASS and record the time after each change: those numbers are the evidence for your presentation.

**Where to start?** Timing the naive kernels shows that stage 1 (matrix multiply) takes **about 95%** of the total. Start there. The faster the matrix multiply gets, the larger the share of the other stages, so move on to stages 2-4 next.

**Stage 1: matrix multiply (compute-bound)**
- Why the naive code is slow: every output element reads a row of X and a column of W from global memory again, so the same values are read thousands of times.
- Approaches:
  1. **Shared memory tiling**: a block loads small tiles of X and W into shared memory, and the threads in the block reuse them.
  2. **Register blocking**: each thread computes several outputs (e.g. 4×4 or 8×8) instead of one, reusing values held in registers.
  3. **Vector loads**: read 16 bytes at a time with `float4`.
  4. **Tuning**: the best tile and block sizes differ between GPUs. Try several.
- Tensor Cores would need TF32 or lower precision for this data, so they are not allowed here (rule 4).

**Stage 2: gate (memory-bound)**
- The math is trivial, but it reads all of Y (64 MB) and writes all of Z (64 MB); the time goes into moving memory.
- Approaches:
  1. **Vector loads and stores**: move 16 bytes at a time with `float4`.
  2. Let each thread handle several elements, so the per-element index math (the column index for `b`) is done less often.
  3. Compare your time with how long moving 128 MB takes at your GPU's memory bandwidth. That shows how much is left to gain.

**Stage 3: row normalize (row-wise reduction)**
- Why the naive code is slow: one thread handles one row. Threads in a warp read addresses 4 KB apart, so accesses are not coalesced, and 16384 threads are not enough to fill the GPU.
- Approaches:
  1. Give each row to a block (or a warp) so the threads read consecutive addresses together.
  2. Combine per-thread partial maxima with **warp shuffles** (`__shfl_down_sync` etc.) and shared memory (hierarchical reduction).
  3. A row is only 1024 values (4 KB), so a block can hold it. Computing the max and dividing in one kernel avoids reading Z twice.

**Stage 4: column sum (column-wise reduction)**
- Why the naive code is slow: one `atomicAdd` per element means about 16.7 million atomics on just 1024 addresses.
- Approach: each block first accumulates per-column partial sums over many rows in registers or shared memory, then does one `atomicAdd` per column at the end. Writing the partial sums to `ws` and adding them in a small second kernel also works.
- Changing the order of additions changes the result very slightly, well within the tolerance.

**References**
- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog" (matrix multiply)
- Mark Harris, "Optimizing Parallel Reduction in CUDA" (NVIDIA, reductions)
- NVIDIA CUDA C++ Programming Guide: shared memory, warp shuffle functions, atomic functions

## 8. Analysis tools (optional)

You can do the assignment with the times the program prints. The tools below are not required, but they are useful in the presentation to show **why** the time went down.

- **Nsight Systems (`nsys`)**: time per kernel, gaps between kernels
- **Nsight Compute (`ncu`)**: memory throughput, compute throughput, occupancy and more for a single kernel

A short example is shown in class.

## 9. Deliverables

- Final presentation (team)
- Personal report (individual)
- Code: your team's `main.cu`

Formats and deadlines will be announced separately.
