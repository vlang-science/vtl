# Cross-Language Benchmark Results (`VTL` vs `NumPy` vs `C -O3 -march=native`)

- **Platform:** `Linux-7.3.9-arch1-1-x86_64` (`x86_64`)
- **Python / NumPy:** `Python 3.14.10` / `NumPy 2.5.5`
- **Pinning:** `taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VJOBS=1`
- **VTL Build:** `v -prod -no-prod-options -cflags -O3 -cflags -fno-lto -cflags "-march=native"`
- **C Build:** `gcc -O3 -march=native -lm`

## Matrix Multiplication (`f32`, single-core pinned)

| Operation | Shape | VTL (ms) | VTL Metric | NumPy 2.5.5 (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |
|---|---|---:|---:|---:|---:|---:|
| `la.matmul[f32]` | `512x512` | 2.937 | 91.38 GFLOP/s | 18.551 (14.47 GFLOP/s) | 7.374 (36.40 GFLOP/s) | **6.32x** |
| `autograd.Variable.matmul[f32]` (fwd) | `512x512` | 2.573 | 104.33 GFLOP/s | 18.551 | - | 7.21x |
| `autograd.Variable.matmul[f32]` (fwd+bwd) | `512x512` | 9.610 | 83.80 GFLOP/s | - | - | - |
| `la.matmul[f32]` | `1024x1024` | 20.983 | 102.34 GFLOP/s | 153.569 (13.98 GFLOP/s) | 70.028 (30.67 GFLOP/s) | **7.32x** |
| `autograd.Variable.matmul[f32]` (fwd) | `1024x1024` | 24.548 | 87.48 GFLOP/s | 153.569 | - | 6.26x |
| `autograd.Variable.matmul[f32]` (fwd+bwd) | `1024x1024` | 79.566 | 80.97 GFLOP/s | - | - | - |

## Conv2D (`f32`, `[4, 32, 28, 28] * [64, 32, 3, 3]`, pad=1, stride=1)

| Implementation | Mean (ms) | Min (ms) | Throughput | Speedup vs Scalar Before |
|---|---:|---:|---:|---:|
| VTL `Conv2D f32` (7-deep scalar before) | 67.752 | 67.054 | 1.71 GFLOP/s | 1.00x |
| VTL `Conv2D f32` (`im2col` + AVX2 `sgemm`) | 1.763 | 1.605 | 65.56 GFLOP/s | **38.42x** |
| NumPy 2.5.5 (`sliding_window_view` + `matmul`) | 37.213 | 36.400 | 3.11 GFLOP/s | 1.82x |

## LLM Primitives (`f32`, `[1, 8, 256, 64]`)

| Operation | VTL (ms) | VTL Metric | NumPy 2.5.5 (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |
|---|---:|---:|---:|---:|---:|
| RMSNorm (`[64]`) | 0.066 | 15.80 GB/s | 0.161 (6.53 GB/s) | 0.070 (15.04 GB/s) | **2.42x** |
| Softmax (`dim=-1`) | 0.122 | 8.57 GB/s | 0.399 (2.63 GB/s) | 0.516 (2.03 GB/s) | **3.26x** |
| Tiled Causal SDPA | 6.646 | 10.10 GFLOP/s | 17.506 (3.83 GFLOP/s) | 7.971 (8.42 GFLOP/s) | **2.63x** |

## Safetensors I/O Throughput (`64 MiB` `f32` `[4096, 4096]`)

| Operation | Mean (ms) | Min (ms) | Throughput (MB/s) |
|---|---:|---:|---:|
| `save_safetensors[f32]` | 92.260 | 87.036 | **693.7 MB/s** |
| `load_safetensors[f32]` | 91.324 | 76.713 | **700.8 MB/s** |
