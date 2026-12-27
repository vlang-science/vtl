# VTL Benchmark Results

Consolidated Ryzen 9 5900X measurements from
[`benchmarks/cross_lang/RESULTS.md`](cross_lang/RESULTS.md) and
[`benchmarks/README.md`](README.md).

## 1. Cross-Language `f32` Tensor & ML Suite (`benchmarks/cross_lang/RESULTS.md`)

Pinned single-core execution (`taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`VJOBS=1`) on `Linux-7.3.9-arch1-1-x86_64`, `Python 3.14.10` / `NumPy 2.5.5`, VTL compiled with
`v -prod -no-prod-options -cflags -O3 -cflags -fno-lto -cflags "-march=native"`:

| Operation | Shape | VTL (`ms`) | NumPy 2.5.5 | C `-O3` | vs NumPy |
|---|---|---:|---:|---:|---:|
| `la.matmul[f32]` | `512x512` | `2.937` (91.4 GF) | `18.551 ms` | `7.374 ms` | **6.32x** |
| `Variable.matmul[f32]` | `512x512` | `2.573` (104.3 GF) | `18.551 ms` | - | `7.21x` |
| `la.matmul[f32]` | `1024x1024` | `20.983` (102.3 GF) | `153.569 ms` | `70.028 ms` | **7.32x** |
| `Conv2D f32` (`im2col`) | `[4,32,28,28]` | `1.763` (65.56 GF) | `37.213 ms` | - | **21.11x** |
| `RMSNorm` (`[64]`) | `[1,8,256,64]` | `0.066` (15.80 GB/s) | `0.161 ms` | `0.070 ms` | **2.42x** |
| `Softmax` (`dim=-1`) | `[1,8,256,64]` | `0.122` (8.57 GB/s) | `0.399 ms` | `0.516 ms` | **3.26x** |
| `Tiled Causal SDPA` | `[1,8,256,64]` | `6.646` (10.1 GF) | `17.506 ms` | `7.971 ms` | **2.63x** |

## 2. Safetensors I/O (`64 MiB` `f32` `[4096, 4096]`)

| Operation | Mean (`ms`) | Min (`ms`) | Throughput (`MB/s`) |
|---|---:|---:|---:|
| `save_safetensors[f32]` | `92.260` | `87.036` | **693.7 MB/s** |
| `load_safetensors[f32]` | `91.324` | `76.713` | **700.8 MB/s** |

## 3. Contiguous Autograd & Embedding Microbenchmarks (`benchmarks/README.md`)

Measured on AMD Ryzen 9 5900X (`V 0.5.2`, `GCC 16.2.1`, `-prod -cflags "-march=native"`):

- **Contiguous `Embedding` (`8,192` tokens, width `64`):** Forward `3.34 ms` vs `17.87 ms`
  (`5.4x` vs prior coordinate loop); Backward `3.50 ms` vs `25.51 ms` (`7.3x`).
- **Contiguous `GELU` / `Softplus` backward (`16,384` elements):** `0.2800 ms` vs `795.79 ms`
  (`2,842.1x`) and `0.2341 ms` vs `794.49 ms` (`3,394.7x`).
- **Fused autograd binary gates (`65,536` `f64` elements):** Subtract `0.0918 ms` vs
  `0.3225 ms` (`3.51x`), Multiply `0.0566 ms` vs `0.2915 ms` (`5.15x`), Divide `0.1405 ms` vs
  `0.7586 ms` (`5.40x`).

## 4. Reproduce Locally

```sh
v run benchmarks/vs_numpy/run_matrix.vsh --out-dir /tmp/vtl-bench-out
```
