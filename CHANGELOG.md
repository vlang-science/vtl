# Changelog

All notable changes to `vlang-science/vtl` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2027-01-02

Paired patch release in lockstep with `vlang-science/vsl` `v0.2.1`
(`dependencies: ['vsl@v0.2.1']`).

### Added
- `autograd/arena_scope.c.v`: Adopted V stdlib `vlib/arena` via
  `autograd.StepArena` (`run_step`, `temp_step`, `reset`, `used`, `capacity`,
  `owns`, `free`) for step-scoped scratch memory without GC pressure (#1109).

## [0.2.0] - 2027-01-01

Graduates the `0.2.0-beta.*` series (`v0.2.0-beta.1` through `v0.2.0-beta.10`) to the
first stable `v0.2.0` release, paired in lockstep with `vlang-science/vsl` `v0.2.0`
(`dependencies: ['vsl@v0.2.0']`).

### Highlights
- **Zero-Copy Linear Algebra & In-Place Ops**: Contiguous row-major `f64` zero-copy fast
  paths in `la.dot` and 2D `la.matmul` (eliminating heap copies per call), complex
  LU/Cholesky factorizations (`la`), and 4-wide unrolled contiguous `*_inplace` tensor
  ops (`add_inplace`, `sub_inplace`, `mul_inplace`, `div_inplace`, `scale_inplace`,
  `axpy_inplace`) with non-contiguous fallback and shape mismatch checks.
- **Neural Networks, Attention & Inference**: `Sequential.silu()` alias, full-batch
  `fit(x, y, mut params, step_fn, config)` with optional L2 gradient clipping,
  mode-preserving `evaluate(x, y)`, BLAS GEMM-backed `MultiHeadAttentionLayer` CPU
  forward/backward kernel (~2,000x-3,100x faster with finite f32 overflow recovery via
  f64 recomputation), SIMD-vectorized `RMSNorm`/`LayerNorm`/`Softmax`/`log_softmax`,
  and GGUF v2/v3 metadata reader with `Q4_0`/`Q8_0` KV-cache inference bridge.
- **Core Tensors, Autograd & Optimizers**: Stable `Tensor[T]`, reverse-mode `autograd`
  with retained-graph backward pass, axis-aware `logsumexp`/`logsumexp_masked`/
  `log_softmax`, unified device/memory creation options, explicit interop array copy/view
  APIs, warmup and composable LR schedulers with optimizer LR accessors, Safetensors and
  `.npy`/`.npz` I/O, and optional CUDA/Vulkan/OpenCL GPU compute kernels.
- **Toolchain & Standards**: Upgraded to V `0.5.3` (`vlib/simd`, `sync.parallel_for`),
  migrated tooling to `.vsh`, verified 30-second README quick start, matched `vs_numpy`
  benchmark matrix, and organization governance docs (`SECURITY.md`, `MAINTAINERS.md`,
  `CITATION.cff`, `CODE_OF_CONDUCT.md`).

### Changed
- Graduated from `0.2.0-beta.10` to stable `0.2.0`, paired in lockstep with `vsl@v0.2.0`.

### Testing
- `nn/layers`: Added SIMD-boundary gradient tests for normalization layers (#1104, #1092).

## [0.2.0-beta.10] - 2026-12-31

### Added
- Lockstep beta release paired with `vsl@v0.2.0-beta.10`.
- `inplace_ops.v`: Added 4-wide unrolled contiguous in-place tensor ops
  `add_inplace`, `sub_inplace`, `mul_inplace`, `div_inplace`, `scale_inplace`,
  and `axpy_inplace` with non-contiguous fallback and shape mismatch checks
  (#1098).
- `nn/models/sequential_fit.v`: Added `silu()` alias for `swish()`, full-batch
  `fit(x, y, mut params, step_fn, config)` with optional L2 gradient clipping,
  and mode-preserving `evaluate(x, y)` (#1098).

### Performance
- `la/la.v`: Added zero-copy contiguous row-major `f64` fast paths in `la.dot`
  and 2D `la.matmul`, removing two full heap allocations and copies per call
  (#1098).

### Fixed
- `nn/models/sequential_fit_test.v`: Seeded RNG deterministically
  (`rand.seed([u32(42), 1337])`) to eliminate unlucky XOR initialization
  flakiness (#1101).

## [0.2.0-beta.9] - 2026-12-29

### Performance
- `nn`: moved `MultiHeadAttentionLayer` CPU forward and backward passes to a BLAS GEMM-backed
  kernel (`nn/internal/attention_cpu.v`), delivering ~2,000x-3,100x speedups while preserving
  finite f32 overflow recovery via f64 recomputation and exact integer-type scaling (#1095,
  by `@quaesitor-scientiam`).

### Added
- Lockstep beta release paired with `vsl@v0.2.0-beta.9`.
- `nn`: added comprehensive reference tests covering the f32 overflow fallback paths in the
  attention kernel (#1096, by `@quaesitor-scientiam`).

## [0.2.0-beta.8] - 2026-12-28

### Added
- Lockstep beta release paired with `vsl@v0.2.0-beta.8` and V `0.5.3` master (`d339825c96`).
- `core`: axis-aware `logsumexp`, `logsumexp_masked`, and `log_softmax`.
- `creation`: unified device and memory options for tensor creation helpers.
- `interop`: explicit tensor array copy and view APIs.
- `optim`: warmup and composable learning-rate schedulers with optimizer LR accessors.
- `docs`: verified 30-second quick start in `README.md` and canonical `vlang-science/llama.v`
  attribution link.

### Changed
- Upgraded V toolchain to `0.5.3` master (`d339825c96`), adopting `vlib/simd` and
  `sync.parallel_for`.
- Migrated tooling and benchmark orchestrators to V (`.vsh`).

### Fixed
- `math`: preserved small contributions in `logaddexp2`.

### Performance
- `nn`: vectorized `RMSNorm`, `LayerNorm`, `Softmax`, and `log_softmax` with `vlib/simd`.

## [0.2.0-beta.7] - 2026-12-11

### Added
- Lockstep beta release paired with `vsl@v0.2.0-beta.7`.
- Organization standards parity: `SECURITY.md`, `MAINTAINERS.md`, `CHANGELOG.md`,
  `CITATION.cff`, `CODE_OF_CONDUCT.md`, consolidated `benchmarks/RESULTS.md`, `Makefile`,
  `--skip-examples` / `--examples-only` in `bin/test`, SHA-pinned secondary workflows,
  `graph` registration in `danger-core.mjs`, linter configs, Dependabot, zizmor, and MegaLinter.
- GGUF v2/v3 metadata reader and `Q4_0`/`Q8_0` KV-cache inference bridge (`nn/inference`),
  retained-graph backward pass (`autograd`), and complex LU/Cholesky factorizations (`la`).

## [0.2.0-beta.6] - 2026-12-10

### Added
- Lockstep beta release paired with `vsl@v0.2.0-beta.6` and V `0.5.3` (`60dc762`).
- Beta-stable `Tensor[T]`, reverse-mode `autograd`, `nn` layers/models/losses/optimizers,
  Safetensors I/O, optional CUDA/Vulkan paths, and matched `vs_numpy` benchmark matrix.
