module matrixlib

import math
import os
import runtime
import strconv
import x.json2

pub const max_slowdown = 3.0
pub const svd_sizes = [16, 32, 64, 128]
pub const stat_sizes = [100_000, 1_000_000]
pub const tanh_sizes = [100_000, 1_000_000]

fn is_finite(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn parse_finite_f64(s string) !f64 {
	v := strconv.atof64(s.trim_space()) or { return error('invalid number ${s}') }
	if !is_finite(v) {
		return error('non-finite number ${s}')
	}
	return v
}

fn find_vtl_gflops(report string, op_name string, label string) !f64 {
	mut values := []f64{}
	for line in report.split_into_lines() {
		parts := line.split('|')
		if parts.len != 4 {
			continue
		}
		if parts[0].trim_space() != op_name || parts[1].trim_space() != '512x512' {
			continue
		}
		raw := parts[3].trim_space()
		val := parse_finite_f64(raw) or {
			return error('${label} 512x512 GFLOPS must be finite and positive, got ${raw}')
		}
		values << val
	}
	if values.len != 1 {
		return error('expected one ${label} 512x512 result, found ${values.len}')
	}
	if !is_finite(values[0]) || values[0] <= 0.0 {
		return error('${label} 512x512 GFLOPS must be finite and positive, got ${values[0]}')
	}
	return values[0]
}

fn find_numpy_gflops(report string, op_name string, label string) !f64 {
	mut values := []f64{}
	expected_head := 'numpy ${op_name} 512x512'
	for line in report.split_into_lines() {
		parts := line.split('|')
		if parts.len < 3 {
			continue
		}
		if parts[0].trim_space() != expected_head {
			continue
		}
		p2 := parts[2].trim_space()
		if !p2.ends_with(' GFLOPS') {
			continue
		}
		raw := p2[..p2.len - ' GFLOPS'.len].trim_space()
		val := parse_finite_f64(raw) or {
			return error('${label} 512x512 GFLOPS must be finite and positive, got ${raw}')
		}
		values << val
	}
	if values.len != 1 {
		return error('expected one ${label} 512x512 result, found ${values.len}')
	}
	if !is_finite(values[0]) || values[0] <= 0.0 {
		return error('${label} 512x512 GFLOPS must be finite and positive, got ${values[0]}')
	}
	return values[0]
}

fn extract_section(report string, marker string, label string) !string {
	count := report.count(marker)
	if count != 1 {
		return error('expected one ${label} section, found ${count}')
	}
	after := report.all_after(marker)
	lines := after.split_into_lines()
	mut end_idx := lines.len
	for i := 1; i < lines.len; i++ {
		if lines[i].starts_with('## ') || lines[i].starts_with('### ') {
			end_idx = i
			break
		}
	}
	return lines[..end_idx].join('\n')
}

struct TimingChecksum {
	ms       f64
	checksum f64
}

fn is_digits(s string) bool {
	if s == '' {
		return false
	}
	for ch in s.bytes() {
		if ch < `0` || ch > `9` {
			return false
		}
	}
	return true
}

// find_svd_rows parses reduced SVD timing and checksum rows under a section heading.
pub fn find_svd_rows(report string, heading string, label string) !map[int]TimingChecksum {
	section := extract_section(report, '### ${heading}', '${label} SVD')!
	mut results := map[int]TimingChecksum{}
	for line in section.split_into_lines() {
		parts := line.split('|')
		if parts.len != 3 {
			continue
		}
		dims := parts[0].trim_space().split('x')
		if dims.len != 2 || !is_digits(dims[0]) || !is_digits(dims[1]) {
			continue
		}
		rows := dims[0].int()
		cols := dims[1].int()
		mean_ms := parse_finite_f64(parts[1]) or {
			return error('${label} SVD time for ${rows}x${rows} must be finite and positive')
		}
		checksum := parse_finite_f64(parts[2]) or {
			return error('${label} SVD checksum for ${rows}x${rows} must be finite')
		}
		if rows != cols || rows !in svd_sizes {
			return error('unexpected ${label} SVD shape ${rows}x${cols}')
		}
		if rows in results {
			return error('duplicate ${label} SVD result for ${rows}x${rows}')
		}
		if mean_ms <= 0.0 {
			return error('${label} SVD time for ${rows}x${rows} must be finite and positive')
		}
		results[rows] = TimingChecksum{
			ms:       mean_ms
			checksum: checksum
		}
	}
	for sz in svd_sizes {
		if sz !in results {
			return error('expected ${label} SVD results for sizes ${svd_sizes}')
		}
	}
	return results
}

// svd_benchmark_group builds the reduced-svd benchmark group JSON map.
pub fn svd_benchmark_group(report string, backend string, heading string) !map[string]json2.Any {
	vtl_rows := find_svd_rows(report, heading, 'VTL ${backend}')!
	numpy_rows := find_svd_rows(report, 'NumPy reduced SVD', 'NumPy')!
	mut results := []json2.Any{cap: svd_sizes.len}
	for sz in svd_sizes {
		vr := vtl_rows[sz]
		nr := numpy_rows[sz]
		slowdown := nr.ms / vr.ms
		if !is_finite(slowdown) {
			return error('SVD slowdown for ${backend} at ${sz}x${sz} is not finite')
		}
		mut entry := map[string]json2.Any{}
		entry['backend'] = json2.Any(backend)
		entry['dtype'] = json2.Any('f64')
		entry['shape'] = json2.Any([json2.Any(sz), json2.Any(sz)])
		entry['vtl_mean_ms'] = json2.Any(vr.ms)
		entry['numpy_mean_ms'] = json2.Any(nr.ms)
		entry['numpy_over_vtl'] = json2.Any(slowdown)
		entry['vtl_checksum'] = json2.Any(vr.checksum)
		entry['numpy_checksum'] = json2.Any(nr.checksum)
		results << json2.Any(entry)
	}
	mut group := map[string]json2.Any{}
	group['benchmark'] = json2.Any('reduced-svd')
	group['unit'] = json2.Any('ms')
	group['baseline'] = json2.Any('numpy')
	group['results'] = json2.Any(results)
	return group
}

// find_stat_rows parses contiguous sum/mean rows under a section heading.
pub fn find_stat_rows(report string, heading string, source string) !map[string]TimingChecksum {
	section := extract_section(report, '### ${heading}', '${source} statistics')!
	mut results := map[string]TimingChecksum{}
	for line in section.split_into_lines() {
		parts := line.split('|')
		if parts.len != 4 {
			continue
		}
		p0 := parts[0].trim_space()
		if !p0.starts_with(source + '_') {
			continue
		}
		op := p0[source.len + 1..]
		if op !in ['sum', 'mean'] {
			continue
		}
		p1 := parts[1].trim_space()
		if !is_digits(p1) {
			continue
		}
		p3 := parts[3].trim_space()
		if !p3.starts_with('checksum=') {
			continue
		}
		size := p1.int()
		mean_ms := parse_finite_f64(parts[2]) or {
			return error('${source} ${op} time for size ${size} must be finite and positive')
		}
		checksum := parse_finite_f64(p3['checksum='.len..]) or {
			return error('${source} ${op} checksum for size ${size} must be finite')
		}
		if size !in stat_sizes {
			return error('unexpected ${source} ${op} size ${size}')
		}
		key := '${op}:${size}'
		if key in results {
			return error('duplicate ${source} ${op} result for size ${size}')
		}
		if mean_ms <= 0.0 {
			return error('${source} ${op} time for size ${size} must be finite and positive')
		}
		results[key] = TimingChecksum{
			ms:       mean_ms
			checksum: checksum
		}
	}
	for op in ['sum', 'mean'] {
		for sz in stat_sizes {
			if '${op}:${sz}' !in results {
				return error('expected ${source} sum/mean results for sizes ${stat_sizes}')
			}
		}
	}
	return results
}

// statistics_benchmark_group builds the contiguous-statistics benchmark group JSON map.
pub fn statistics_benchmark_group(report string) !map[string]json2.Any {
	vtl_rows := find_stat_rows(report, 'VTL contiguous sum/mean', 'vtl')!
	numpy_rows := find_stat_rows(report, 'NumPy contiguous sum/mean', 'numpy')!
	mut results := []json2.Any{}
	for op in ['sum', 'mean'] {
		for sz in stat_sizes {
			vr := vtl_rows['${op}:${sz}']
			nr := numpy_rows['${op}:${sz}']
			checksum_error := math.abs(vr.checksum - nr.checksum)
			tol := 1e-8 * math.max(1.0, math.abs(nr.checksum))
			if checksum_error > tol {
				return error('${op} checksum mismatch at size ${sz}: VTL ${vr.checksum}, NumPy ${nr.checksum}')
			}
			slowdown := nr.ms / vr.ms
			if !is_finite(slowdown) {
				return error('${op} slowdown at size ${sz} is not finite')
			}
			mut entry := map[string]json2.Any{}
			entry['operation'] = json2.Any(op)
			entry['dtype'] = json2.Any('f64')
			entry['shape'] = json2.Any([json2.Any(sz)])
			entry['vtl_mean_ms'] = json2.Any(vr.ms)
			entry['numpy_mean_ms'] = json2.Any(nr.ms)
			entry['numpy_over_vtl'] = json2.Any(slowdown)
			entry['vtl_checksum'] = json2.Any(vr.checksum)
			entry['numpy_checksum'] = json2.Any(nr.checksum)
			entry['checksum_abs_error'] = json2.Any(checksum_error)
			entry['correctness_status'] = json2.Any('pass')
			results << json2.Any(entry)
		}
	}
	mut group := map[string]json2.Any{}
	group['benchmark'] = json2.Any('contiguous-statistics')
	group['unit'] = json2.Any('ms')
	group['baseline'] = json2.Any('numpy')
	group['results'] = json2.Any(results)
	return group
}

// find_tanh_rows parses contiguous tanh rows under a section heading.
pub fn find_tanh_rows(report string, heading string, source string) !map[int]TimingChecksum {
	section := extract_section(report, '### ${heading}', '${source} tanh')!
	mut results := map[int]TimingChecksum{}
	expected_p0 := '${source}_tanh'
	for line in section.split_into_lines() {
		parts := line.split('|')
		if parts.len != 4 {
			continue
		}
		if parts[0].trim_space() != expected_p0 {
			continue
		}
		p1 := parts[1].trim_space()
		if !is_digits(p1) {
			continue
		}
		p3 := parts[3].trim_space()
		if !p3.starts_with('checksum=') {
			continue
		}
		size := p1.int()
		mean_ms := parse_finite_f64(parts[2]) or {
			return error('${source} tanh time for size ${size} must be finite and positive')
		}
		checksum := parse_finite_f64(p3['checksum='.len..]) or {
			return error('${source} tanh checksum for size ${size} must be finite')
		}
		if size !in tanh_sizes {
			return error('unexpected ${source} tanh size ${size}')
		}
		if size in results {
			return error('duplicate ${source} tanh result for size ${size}')
		}
		if mean_ms <= 0.0 {
			return error('${source} tanh time for size ${size} must be finite and positive')
		}
		results[size] = TimingChecksum{
			ms:       mean_ms
			checksum: checksum
		}
	}
	for sz in tanh_sizes {
		if sz !in results {
			return error('expected ${source} tanh results for sizes ${tanh_sizes}')
		}
	}
	return results
}

// tanh_benchmark_group builds the contiguous-tanh benchmark group JSON map.
pub fn tanh_benchmark_group(report string) !map[string]json2.Any {
	vtl_rows := find_tanh_rows(report, 'VTL contiguous tanh', 'vtl')!
	numpy_rows := find_tanh_rows(report, 'NumPy contiguous tanh', 'numpy')!
	mut results := []json2.Any{}
	for sz in tanh_sizes {
		vr := vtl_rows[sz]
		nr := numpy_rows[sz]
		checksum_error := math.abs(vr.checksum - nr.checksum)
		tol := 1e-4 * math.max(1.0, math.abs(nr.checksum))
		if checksum_error > tol {
			return error('tanh checksum mismatch at size ${sz}: VTL ${vr.checksum}, NumPy ${nr.checksum}')
		}
		slowdown := nr.ms / vr.ms
		if !is_finite(slowdown) {
			return error('tanh slowdown at size ${sz} is not finite')
		}
		mut entry := map[string]json2.Any{}
		entry['operation'] = json2.Any('tanh')
		entry['dtype'] = json2.Any('f64')
		entry['shape'] = json2.Any([json2.Any(sz)])
		entry['vtl_mean_ms'] = json2.Any(vr.ms)
		entry['numpy_mean_ms'] = json2.Any(nr.ms)
		entry['numpy_over_vtl'] = json2.Any(slowdown)
		entry['vtl_checksum'] = json2.Any(vr.checksum)
		entry['numpy_checksum'] = json2.Any(nr.checksum)
		entry['checksum_abs_error'] = json2.Any(checksum_error)
		entry['correctness_status'] = json2.Any('pass')
		results << json2.Any(entry)
	}
	mut group := map[string]json2.Any{}
	group['benchmark'] = json2.Any('contiguous-tanh')
	group['unit'] = json2.Any('ms')
	group['baseline'] = json2.Any('numpy')
	group['results'] = json2.Any(results)
	return group
}

fn env_or_null(name string) json2.Any {
	val := os.getenv_opt(name) or { return json2.null }
	return json2.Any(val)
}

// environment_metadata collects host and toolchain metadata for benchmark JSON payloads.
pub fn environment_metadata() map[string]json2.Any {
	u := os.uname()
	mut env := map[string]json2.Any{}
	env['os'] = json2.Any('${u.sysname}-${u.release}-${u.machine}')
	env['machine'] = json2.Any(u.machine)
	env['processor'] = if u.machine != '' { json2.Any(u.machine) } else { json2.null }
	env['logical_cpu_count'] = json2.Any(runtime.nr_cpus())
	py_res := os.exec(['python3', '-c', 'import platform; print(platform.python_version())'])
	env['python_version'] = if py_res.exit_code == 0 && py_res.output.trim_space() != '' {
		json2.Any(py_res.output.trim_space())
	} else {
		json2.null
	}
	env['v_version'] = env_or_null('VTL_V_VERSION')
	env['c_compiler'] = env_or_null('VTL_C_COMPILER')
	env['numpy_version'] = env_or_null('VTL_NUMPY_VERSION')
	return env
}

struct MatmulCase {
	dtype   string
	op_name string
}

struct MatmulResult {
	dtype        string
	vtl_gflops   f64
	numpy_gflops f64
	slowdown     f64
}

// check_report evaluates the CPU GEMM performance budget, optionally annotating the report and writing JSON.
pub fn check_report(path string, annotate bool, json_path string) int {
	report := os.read_file(path) or {
		eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
		return 2
	}

	cases := [
		MatmulCase{
			dtype:   'f64'
			op_name: 'gemm'
		},
		MatmulCase{
			dtype:   'f32'
			op_name: 'gemm_f32'
		},
	]

	mut failures := []string{}
	mut results := []MatmulResult{}
	for c in cases {
		vtl_gflops := find_vtl_gflops(report, c.op_name, 'VTL ${c.dtype}') or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
		numpy_gflops := find_numpy_gflops(report, c.op_name, 'NumPy ${c.dtype}') or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
		slowdown := numpy_gflops / vtl_gflops
		results << MatmulResult{
			dtype:        c.dtype
			vtl_gflops:   vtl_gflops
			numpy_gflops: numpy_gflops
			slowdown:     slowdown
		}
		println('${c.dtype} 512x512: VTL ${vtl_gflops:.2f} GFLOPS, NumPy ${numpy_gflops:.2f} GFLOPS, slowdown ${slowdown:.2f}x')
		if slowdown > max_slowdown {
			failures << '${c.dtype} slowdown ${slowdown:.2f}x exceeds ${max_slowdown:.1f}x'
		}
	}

	if json_path != '' {
		mut gemm_results := []json2.Any{cap: results.len}
		for r in results {
			mut item := map[string]json2.Any{}
			item['dtype'] = json2.Any(r.dtype)
			item['shape'] = json2.Any([json2.Any(512), json2.Any(512)])
			item['vtl_gflops'] = json2.Any(r.vtl_gflops)
			item['numpy_gflops'] = json2.Any(r.numpy_gflops)
			item['slowdown'] = json2.Any(r.slowdown)
			item['status'] = json2.Any(if r.slowdown > max_slowdown { 'fail' } else { 'pass' })
			gemm_results << json2.Any(item)
		}
		mut gemm_group := map[string]json2.Any{}
		gemm_group['benchmark'] = json2.Any('cpu-gemm')
		gemm_group['max_slowdown'] = json2.Any(max_slowdown)
		gemm_group['results'] = json2.Any(gemm_results)

		svd_pv := svd_benchmark_group(report, 'pure-v', 'VTL reduced SVD pure-V') or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
		svd_la := svd_benchmark_group(report, 'lapacke', 'VTL reduced SVD LAPACKE') or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
		stats_grp := statistics_benchmark_group(report) or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
		tanh_grp := tanh_benchmark_group(report) or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}

		mut payload := map[string]json2.Any{}
		payload['schema_version'] = json2.Any(2)
		payload['environment'] = json2.Any(environment_metadata())
		payload['benchmarks'] = json2.Any([
			json2.Any(gemm_group),
			json2.Any(svd_pv),
			json2.Any(svd_la),
			json2.Any(stats_grp),
			json2.Any(tanh_grp),
		])
		encoded := json2.encode(json2.Any(payload), prettify: true) + '\n'
		os.write_file(json_path, encoded) or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
	}

	if annotate {
		mut summary := [
			'## CPU GEMM performance budget',
			'',
			'| dtype | shape | VTL CBLAS GFLOPS | NumPy GFLOPS | NumPy / VTL | budget |',
			'| --- | ---: | ---: | ---: | ---: | --- |',
		]
		for r in results {
			status := if r.slowdown > max_slowdown { 'FAIL' } else { 'PASS' }
			summary << '| ${r.dtype} | 512×512 | ${r.vtl_gflops:.2f} | ${r.numpy_gflops:.2f} | ${r.slowdown:.2f}× | ${status} |'
		}
		updated := report.trim_right('\r\n \t') + '\n\n' + summary.join('\n') + '\n'
		os.write_file(path, updated) or {
			eprintln('cannot evaluate CPU GEMM performance budget: ${err}')
			return 2
		}
		return 0
	}

	if failures.len > 0 {
		eprintln('CPU GEMM performance budget failed: ${failures.join('; ')}')
		eprintln('A maintainer may apply the performance-exempt label with a rationale.')
		return 1
	}
	return 0
}
