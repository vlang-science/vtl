#!/usr/bin/env -S v run

// Reproducible pinned cross-language benchmark suite: VTL vs NumPy vs C (-O3 -march=native).

import math
import os
import runtime
import time
import x.json2

const numpy_bench_script = '
import json, platform, time
import numpy as np

results = {}

for n, warmups, iters in [(512, 3, 10), (1024, 2, 5)]:
    i_idx = np.arange(n, dtype=np.int64)[:, None]
    j_idx = np.arange(n, dtype=np.int64)[None, :]
    a = (((i_idx * 17 + j_idx * 13) % 997) + 1).astype(np.float32) / 997.0
    b = (((i_idx * 7 + j_idx * 19) % 991) + 1).astype(np.float32) / 991.0
    for _ in range(warmups):
        _ = a @ b
    samples = []
    chk = 0.0
    mid = n * n // 2 + n // 2
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        c = a @ b
        samples.append((time.perf_counter_ns() - t0) / 1e6)
        flat = c.ravel()
        chk += float(flat[0]) + float(flat[mid])
    mean_ms = float(np.mean(samples))
    min_ms = float(np.min(samples))
    results[f"np_matmul_f32_{n}"] = {
        "mean_ms": mean_ms, "min_ms": min_ms,
        "metric": (2.0 * n * n * n) / (mean_ms * 1e6), "unit": "GFLOP/s", "checksum": chk,
    }

batch, in_ch, out_ch, h, w, k = 4, 32, 64, 28, 28, 3
x = (((np.arange(batch * in_ch * h * w, dtype=np.int64) * 13) % 101 - 50).astype(np.float32) / 101.0).reshape(batch, in_ch, h, w)
wt = (((np.arange(out_ch * in_ch * k * k, dtype=np.int64) * 7) % 37 - 18).astype(np.float32) / 37.0).reshape(out_ch, in_ch * k * k)
bias = (np.arange(1, out_ch + 1, dtype=np.float32) / 64.0).reshape(1, out_ch, 1)

def np_conv2d():
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(2, 3))
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(batch, h * w, in_ch * k * k)
    out = np.matmul(cols, wt.T).transpose(0, 2, 1) + bias
    return out.reshape(batch, out_ch, h, w)

for _ in range(3):
    _ = np_conv2d()
samples = []
chk = 0.0
for idx in range(10):
    t0 = time.perf_counter_ns()
    out = np_conv2d()
    samples.append((time.perf_counter_ns() - t0) / 1e6)
    if idx == 0:
        chk = float(np.sum(out, dtype=np.float64))
mean_ms = float(np.mean(samples))
flops = 2.0 * batch * out_ch * h * w * in_ch * k * k
results["np_conv2d_f32"] = {
    "mean_ms": mean_ms, "min_ms": float(np.min(samples)),
    "metric": flops / (mean_ms * 1e6), "unit": "GFLOP/s", "checksum": chk,
}

total = 1 * 8 * 256 * 64
xr = (((np.arange(total, dtype=np.int64) * 19) % 43 - 21).astype(np.float32) / 21.0).reshape(1, 8, 256, 64)
wr = (0.5 + np.arange(64, dtype=np.float32) / 64.0)

def np_rms_norm():
    inv_rms = np.float32(1.0) / np.sqrt(np.mean(xr * xr, axis=-1, keepdims=True) + np.float32(1e-5))
    return xr * inv_rms * wr

for _ in range(5):
    _ = np_rms_norm()
samples = []
chk = 0.0
for idx in range(20):
    t0 = time.perf_counter_ns()
    out = np_rms_norm()
    samples.append((time.perf_counter_ns() - t0) / 1e6)
    if idx == 0:
        chk = float(np.sum(out, dtype=np.float64))
mean_ms = float(np.mean(samples))
results["np_rms_norm_f32"] = {
    "mean_ms": mean_ms, "min_ms": float(np.min(samples)),
    "metric": (2.0 * total * 4.0) / (mean_ms * 1e6), "unit": "GB/s", "checksum": chk,
}

xs = (((np.arange(total, dtype=np.int64) * 17) % 37 - 18).astype(np.float32) / 18.0).reshape(1, 8, 256, 64)

def np_softmax():
    e = np.exp(xs - np.max(xs, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

for _ in range(5):
    _ = np_softmax()
samples = []
chk = 0.0
for idx in range(20):
    t0 = time.perf_counter_ns()
    out = np_softmax()
    samples.append((time.perf_counter_ns() - t0) / 1e6)
    if idx == 0:
        chk = float(np.sum(out, dtype=np.float64))
mean_ms = float(np.mean(samples))
results["np_softmax_f32"] = {
    "mean_ms": mean_ms, "min_ms": float(np.min(samples)),
    "metric": (2.0 * total * 4.0) / (mean_ms * 1e6), "unit": "GB/s", "checksum": chk,
}

q = (((np.arange(total, dtype=np.int64) * 13) % 31 - 15).astype(np.float32) / 15.0).reshape(1, 8, 256, 64)
k_t = (((np.arange(total, dtype=np.int64) * 17) % 29 - 14).astype(np.float32) / 14.0).reshape(1, 8, 256, 64)
v_t = (((np.arange(total, dtype=np.int64) * 23) % 37 - 18).astype(np.float32) / 18.0).reshape(1, 8, 256, 64)
mask = np.triu(np.full((256, 256), -1e9, dtype=np.float32), k=1)
scale = np.float32(1.0 / np.sqrt(64.0))

def np_sdpa():
    scores = np.matmul(q, k_t.swapaxes(-1, -2)) * scale + mask
    e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs = e / np.sum(e, axis=-1, keepdims=True)
    return np.matmul(probs, v_t)

for _ in range(3):
    _ = np_sdpa()
samples = []
chk = 0.0
for idx in range(10):
    t0 = time.perf_counter_ns()
    out = np_sdpa()
    samples.append((time.perf_counter_ns() - t0) / 1e6)
    if idx == 0:
        chk = float(np.sum(out, dtype=np.float64))
mean_ms = float(np.mean(samples))
flops = 2.0 * 1 * 8 * 256 * 256 * 64
results["np_causal_sdpa_f32"] = {
    "mean_ms": mean_ms, "min_ms": float(np.min(samples)),
    "metric": flops / (mean_ms * 1e6), "unit": "GFLOP/s", "checksum": chk,
}

print(json.dumps({
    "python_version": platform.python_version(),
    "numpy_version": np.__version__,
    "results": results,
}))
'

fn pinned_env() map[string]string {
	mut env := os.environ()
	env['OPENBLAS_NUM_THREADS'] = '1'
	env['OMP_NUM_THREADS'] = '1'
	env['MKL_NUM_THREADS'] = '1'
	env['NUMEXPR_NUM_THREADS'] = '1'
	env['VJOBS'] = '1'
	return env
}

fn run_with_env(cmd []string, env map[string]string, cwd string) string {
	exe := os.find_abs_path_of_executable(cmd[0]) or { cmd[0] }
	mut p := os.new_process(exe)
	if cmd.len > 1 {
		p.set_args(cmd[1..])
	}
	if cwd != '' {
		p.set_work_folder(cwd)
	}
	p.set_environment(env)
	p.set_redirect_stdio()
	p.run()
	out := p.stdout_slurp()
	err_out := p.stderr_slurp()
	p.wait()
	code := p.code
	p.close()
	if code != 0 {
		eprintln('command failed (${code}): ${cmd.join(' ')}\n${err_out}')
		exit(code)
	}
	return out
}

fn run_pinned(cmd []string, env map[string]string, cwd string) string {
	mut full := []string{}
	if _ := os.find_abs_path_of_executable('taskset') {
		full << ['taskset', '-c', '0']
	}
	full << cmd
	return run_with_env(full, env, cwd)
}

fn parse_json_lines(output string) map[string]map[string]json2.Any {
	mut parsed := map[string]map[string]json2.Any{}
	for line in output.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('{') && trimmed.ends_with('}') {
			val := json2.decode[json2.Any](trimmed) or { continue }
			m := val.as_map()
			name := (m['name'] or { json2.null }).str()
			if name != '' {
				parsed[name] = m
			}
		}
	}
	return parsed
}

fn fnum(m map[string]json2.Any, key string) f64 {
	return (m[key] or { json2.Any(0.0) }).f64()
}

fn fstr(m map[string]json2.Any, key string) string {
	return (m[key] or { json2.null }).str()
}

fn main() {
	bench_dir := os.abs_path(os.dir(@FILE))
	repo_root := os.dir(os.dir(bench_dir))
	vmodules_root := os.join_path(os.home_dir(), '.vmodules')
	tmp_dir := os.join_path(os.temp_dir(), 'vtl_cross_lang_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or {
		eprintln('failed to create temp dir: ${err}')
		exit(1)
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	vtl_bin := os.join_path(tmp_dir, 'vtl_cross_lang_bench')
	c_bin := os.join_path(tmp_dir, 'c_cross_lang_bench')

	run_with_env(['gcc', '-O3', '-march=native', os.join_path(bench_dir, 'c_ref.c'), '-o', c_bin,
		'-lm'], os.environ(), '')

	mut v_env := pinned_env()
	v_env['VMODULES'] = '${os.dir(repo_root)}:${vmodules_root}'
	v_build_dir := if os.is_dir(vmodules_root) { vmodules_root } else { os.dir(repo_root) }
	run_with_env([
		'v',
		'-prod',
		'-no-prod-options',
		'-cflags',
		'-O3',
		'-cflags',
		'-fno-lto',
		'-cflags',
		'-march=native',
		'-o',
		vtl_bin,
		os.join_path(bench_dir, 'vtl_bench.v'),
	], v_env, v_build_dir)

	pin_env := pinned_env()
	vtl_out := run_pinned([vtl_bin], pin_env, '')
	c_out := run_pinned([c_bin], pin_env, '')
	np_out := run_pinned(['python3', '-c', numpy_bench_script], pin_env, '')

	vtl_res := parse_json_lines(vtl_out)
	c_res := parse_json_lines(c_out)
	np_payload := (json2.decode[json2.Any](np_out.trim_space()) or {
		eprintln('failed to parse NumPy JSON output: ${err}')
		exit(1)
	}).as_map()
	py_ver := fstr(np_payload, 'python_version')
	np_ver := fstr(np_payload, 'numpy_version')
	np_raw_map := (np_payload['results'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	mut np_res := map[string]map[string]json2.Any{}
	for k, v in np_raw_map {
		np_res[k] = v.as_map()
	}

	parity_checks := [
		['la_matmul_f32_512', 'np_matmul_f32_512', 'c_matmul_f32_512', '0.01'],
		['la_matmul_f32_1024', 'np_matmul_f32_1024', 'c_matmul_f32_1024', '0.1'],
		['conv2d_f32_im2col_gemm', 'np_conv2d_f32', '', '1.0'],
		['rms_norm_f32', 'np_rms_norm_f32', 'c_rms_norm_f32', '1.0'],
		['softmax_f32', 'np_softmax_f32', 'c_softmax_f32', '0.1'],
		['tiled_causal_sdpa_f32', 'np_causal_sdpa_f32', 'c_causal_sdpa_f32', '1.0'],
	]
	for p in parity_checks {
		vk, nk, ck := p[0], p[1], p[2]
		tol := p[3].f64()
		vc := fnum(vtl_res[vk], 'checksum')
		nc := fnum(np_res[nk], 'checksum')
		if math.abs(vc - nc) > tol {
			eprintln('Parity mismatch ${vk}: VTL=${vc} vs NumPy=${nc}')
			exit(1)
		}
		if ck != '' {
			cc := fnum(c_res[ck], 'checksum')
			if math.abs(vc - cc) > tol {
				eprintln('Parity mismatch ${vk}: VTL=${vc} vs C=${cc}')
				exit(1)
			}
		}
	}

	u := os.uname()
	plat := '${u.sysname}-${u.release}-${u.machine}'
	_ = runtime.nr_cpus()

	mut lines := [
		'# Cross-Language Benchmark Results (`VTL` vs `NumPy` vs `C -O3 -march=native`)',
		'',
		'- **Platform:** `${plat}` (`${u.machine}`)',
		'- **Python / NumPy:** `Python ${py_ver}` / `NumPy ${np_ver}`',
		'- **Pinning:** `taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VJOBS=1`',
		'- **VTL Build:** `v -prod -no-prod-options -cflags -O3 -cflags -fno-lto -cflags "-march=native"`',
		'- **C Build:** `gcc -O3 -march=native -lm`',
		'',
		'## Matrix Multiplication (`f32`, single-core pinned)',
		'',
		'| Operation | Shape | VTL (ms) | VTL Metric | NumPy ${np_ver} (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |',
		'|---|---|---:|---:|---:|---:|---:|',
	]

	for n in [512, 1024] {
		la_r := vtl_res['la_matmul_f32_${n}']
		np_r := np_res['np_matmul_f32_${n}']
		c_r := c_res['c_matmul_f32_${n}']
		ratio := fnum(np_r, 'mean_ms') / fnum(la_r, 'mean_ms')
		lines << '| `la.matmul[f32]` | `${n}x${n}` | ${fnum(la_r, 'mean_ms'):.3f} | ${fnum(la_r, 'metric'):.2f} GFLOP/s | ${fnum(np_r, 'mean_ms'):.3f} (${fnum(np_r, 'metric'):.2f} GFLOP/s) | ${fnum(c_r, 'mean_ms'):.3f} (${fnum(c_r, 'metric'):.2f} GFLOP/s) | **${ratio:.2f}x** |'
		ag_fwd := vtl_res['autograd_matmul_fwd_f32_${n}']
		ag_bwd := vtl_res['autograd_matmul_fwdbwd_f32_${n}']
		lines << '| `autograd.Variable.matmul[f32]` (fwd) | `${n}x${n}` | ${fnum(ag_fwd, 'mean_ms'):.3f} | ${fnum(ag_fwd, 'metric'):.2f} GFLOP/s | ${fnum(np_r, 'mean_ms'):.3f} | - | ${fnum(np_r, 'mean_ms') / fnum(ag_fwd, 'mean_ms'):.2f}x |'
		lines << '| `autograd.Variable.matmul[f32]` (fwd+bwd) | `${n}x${n}` | ${fnum(ag_bwd, 'mean_ms'):.3f} | ${fnum(ag_bwd, 'metric'):.2f} GFLOP/s | - | - | - |'
	}

	conv_before := vtl_res['conv2d_f32_scalar_before']
	conv_after := vtl_res['conv2d_f32_im2col_gemm']
	conv_np := np_res['np_conv2d_f32']
	conv_speedup := fnum(conv_before, 'mean_ms') / fnum(conv_after, 'mean_ms')
	lines << [
		'',
		'## Conv2D (`f32`, `[4, 32, 28, 28] * [64, 32, 3, 3]`, pad=1, stride=1)',
		'',
		'| Implementation | Mean (ms) | Min (ms) | Throughput | Speedup vs Scalar Before |',
		'|---|---:|---:|---:|---:|',
		'| VTL `Conv2D f32` (7-deep scalar before) | ${fnum(conv_before, 'mean_ms'):.3f} | ${fnum(conv_before, 'min_ms'):.3f} | ${fnum(conv_before, 'metric'):.2f} GFLOP/s | 1.00x |',
		'| VTL `Conv2D f32` (`im2col` + AVX2 `sgemm`) | ${fnum(conv_after, 'mean_ms'):.3f} | ${fnum(conv_after, 'min_ms'):.3f} | ${fnum(conv_after, 'metric'):.2f} GFLOP/s | **${conv_speedup:.2f}x** |',
		'| NumPy ${np_ver} (`sliding_window_view` + `matmul`) | ${fnum(conv_np, 'mean_ms'):.3f} | ${fnum(conv_np, 'min_ms'):.3f} | ${fnum(conv_np, 'metric'):.2f} GFLOP/s | ${fnum(conv_before, 'mean_ms') / fnum(conv_np, 'mean_ms'):.2f}x |',
		'',
		'## LLM Primitives (`f32`, `[1, 8, 256, 64]`)',
		'',
		'| Operation | VTL (ms) | VTL Metric | NumPy ${np_ver} (ms) | C `-O3 -march=native` (ms) | VTL vs NumPy |',
		'|---|---:|---:|---:|---:|---:|',
	]

	for spec in [
		['RMSNorm (`[64]`)', 'rms_norm_f32', 'np_rms_norm_f32', 'c_rms_norm_f32'],
		['Softmax (`dim=-1`)', 'softmax_f32', 'np_softmax_f32', 'c_softmax_f32'],
		['Tiled Causal SDPA', 'tiled_causal_sdpa_f32', 'np_causal_sdpa_f32', 'c_causal_sdpa_f32'],
	] {
		vr := vtl_res[spec[1]]
		nr := np_res[spec[2]]
		cr := c_res[spec[3]]
		lines << '| ${spec[0]} | ${fnum(vr, 'mean_ms'):.3f} | ${fnum(vr, 'metric'):.2f} ${fstr(vr, 'unit')} | ${fnum(nr, 'mean_ms'):.3f} (${fnum(nr, 'metric'):.2f} ${fstr(nr, 'unit')}) | ${fnum(cr, 'mean_ms'):.3f} (${fnum(cr, 'metric'):.2f} ${fstr(cr, 'unit')}) | **${fnum(nr, 'mean_ms') / fnum(vr, 'mean_ms'):.2f}x** |'
	}

	st_s := vtl_res['safetensors_save_f32_64mib']
	st_l := vtl_res['safetensors_load_f32_64mib']
	lines << [
		'',
		'## Safetensors I/O Throughput (`64 MiB` `f32` `[4096, 4096]`)',
		'',
		'| Operation | Mean (ms) | Min (ms) | Throughput (MB/s) |',
		'|---|---:|---:|---:|',
		'| `save_safetensors[f32]` | ${fnum(st_s, 'mean_ms'):.3f} | ${fnum(st_s, 'min_ms'):.3f} | **${fnum(st_s, 'metric'):.1f} MB/s** |',
		'| `load_safetensors[f32]` | ${fnum(st_l, 'mean_ms'):.3f} | ${fnum(st_l, 'min_ms'):.3f} | **${fnum(st_l, 'metric'):.1f} MB/s** |',
		'',
	]

	report := lines.join('\n')
	os.write_file(os.join_path(bench_dir, 'RESULTS.md'), report) or {
		eprintln('failed to write RESULTS.md: ${err}')
		exit(1)
	}
	print(report)
}
