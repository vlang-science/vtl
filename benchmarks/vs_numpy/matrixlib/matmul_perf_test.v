module matrixlib

import math
import os
import time
import x.json2

fn make_report(vtl_f64 f64, vtl_f32 f64) string {
	return 'gemm | 512x512 | 3.0 | ${vtl_f64}
gemm_f32 | 512x512 | 2.0 | ${vtl_f32}
numpy gemm 512x512 | 2.5 ms | 100.0 GFLOPS | 1.0
numpy gemm_f32 512x512 | 1.8 ms | 210.0 GFLOPS | 1.0
### VTL reduced SVD pure-V
16x16    | 1.0 | 10.0
32x32    | 2.0 | 20.0
64x64    | 3.0 | 30.0
128x128  | 4.0 | 40.0
### VTL reduced SVD LAPACKE
16x16    | 0.5 | 10.0
32x32    | 1.0 | 20.0
64x64    | 1.5 | 30.0
128x128  | 2.0 | 40.0
### NumPy reduced SVD
16x16    | 0.25 | 10.0
32x32    | 0.5 | 20.0
64x64    | 0.75 | 30.0
128x128  | 1.0 | 40.0
### VTL contiguous sum/mean
vtl_sum | 100000 | 1.0 | checksum=500.0
vtl_mean | 100000 | 1.0 | checksum=5.0
vtl_sum | 1000000 | 2.0 | checksum=5000.0
vtl_mean | 1000000 | 2.0 | checksum=5.0
### NumPy contiguous sum/mean
numpy_sum | 100000 | 0.5 | checksum=500.0
numpy_mean | 100000 | 0.5 | checksum=5.0
numpy_sum | 1000000 | 1.0 | checksum=5000.0
numpy_mean | 1000000 | 1.0 | checksum=5.0
### VTL contiguous tanh
vtl_tanh | 100000 | 1.0 | checksum=100.0
vtl_tanh | 1000000 | 2.0 | checksum=1000.0
### NumPy contiguous tanh
numpy_tanh | 100000 | 0.5 | checksum=100.0
numpy_tanh | 1000000 | 1.0 | checksum=1000.0
'
}

fn temp_dir(name string) string {
	dir := os.join_path(os.temp_dir(), '${name}_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn run_report(contents string) int {
	dir := temp_dir('matmul_perf_test')
	defer {
		os.rmdir_all(dir) or {}
	}
	path := os.join_path(dir, 'report.md')
	os.write_file(path, contents) or { panic(err) }
	return check_report(path, false, '')
}

fn test_results_within_budget_pass() {
	assert run_report(make_report(120.0, 200.0)) == 0
}

fn test_slow_f64_result_fails() {
	assert run_report(make_report(20.0, 200.0)) == 1
}

fn test_missing_benchmark_result_fails_closed() {
	assert run_report('gemm | 512x512 | 3.0 | 120.0\n') == 2
}

fn test_non_finite_matmul_result_fails_closed() {
	report := make_report(120.0, 200.0).replace('gemm | 512x512 | 3.0 | 120.0', 'gemm | 512x512 | 3.0 | 1e309')
	assert run_report(report) == 2
}

fn test_annotation_records_ratios_before_enforcement() {
	dir := temp_dir('matmul_perf_annot')
	defer {
		os.rmdir_all(dir) or {}
	}
	path := os.join_path(dir, 'report.md')
	os.write_file(path, make_report(20.0, 200.0)) or { panic(err) }
	assert check_report(path, true, '') == 0
	annotated := os.read_file(path) or { panic(err) }
	assert annotated.contains('| f64 | 512×512 | 20.00 | 100.00 | 5.00× | FAIL |')
}

fn test_writes_machine_readable_gemm_results() {
	dir := temp_dir('matmul_perf_json')
	defer {
		os.rmdir_all(dir) or {}
	}
	report_path := os.join_path(dir, 'report.md')
	json_path := os.join_path(dir, 'results.json')
	os.write_file(report_path, make_report(20.0, 200.0)) or { panic(err) }
	assert check_report(report_path, true, json_path) == 0

	raw := os.read_file(json_path) or { panic(err) }
	results := (json2.decode[json2.Any](raw) or { panic(err) }).as_map()
	assert (results['schema_version'] or { json2.null }).int() == 2
	env := (results['environment'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	for k in ['os', 'machine', 'logical_cpu_count', 'v_version', 'c_compiler', 'numpy_version'] {
		assert k in env
	}
	benchmarks := (results['benchmarks'] or { json2.Any([]json2.Any{}) }).as_array()
	assert benchmarks.len == 5
	b0 := benchmarks[0].as_map()
	assert (b0['benchmark'] or { json2.null }).str() == 'cpu-gemm'
	assert (b0['max_slowdown'] or { json2.null }).f64() == 3.0
	b0_res := (b0['results'] or { json2.Any([]json2.Any{}) }).as_array()
	assert b0_res.len == 2
	assert (b0_res[0].as_map()['status'] or { json2.null }).str() == 'fail'
	assert math.abs((b0_res[1].as_map()['slowdown'] or { json2.null }).f64() - 1.05) < 1e-9
	assert (b0_res[1].as_map()['status'] or { json2.null }).str() == 'pass'

	b1 := benchmarks[1].as_map()
	assert (b1['benchmark'] or { json2.null }).str() == 'reduced-svd'
	assert (b1['baseline'] or { json2.null }).str() == 'numpy'
	b1_r0 := (b1['results'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (b1_r0['backend'] or { json2.null }).str() == 'pure-v'
	assert (b1_r0['numpy_over_vtl'] or { json2.null }).f64() == 0.25

	b2_r0 := (benchmarks[2].as_map()['results'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (b2_r0['backend'] or { json2.null }).str() == 'lapacke'
	assert (b2_r0['numpy_over_vtl'] or { json2.null }).f64() == 0.5

	b3 := benchmarks[3].as_map()
	assert (b3['benchmark'] or { json2.null }).str() == 'contiguous-statistics'
	b3_res := (b3['results'] or { json2.Any([]json2.Any{}) }).as_array()
	assert b3_res.len == 4
	assert (b3_res[0].as_map()['correctness_status'] or { json2.null }).str() == 'pass'

	b4 := benchmarks[4].as_map()
	assert (b4['benchmark'] or { json2.null }).str() == 'contiguous-tanh'
	b4_res := (b4['results'] or { json2.Any([]json2.Any{}) }).as_array()
	assert b4_res.len == 2
	assert (b4_res[0].as_map()['operation'] or { json2.null }).str() == 'tanh'
	assert (b4_res[0].as_map()['correctness_status'] or { json2.null }).str() == 'pass'
}

fn test_json_requires_complete_svd_matrix() {
	dir := temp_dir('matmul_perf_svd')
	defer {
		os.rmdir_all(dir) or {}
	}
	report_path := os.join_path(dir, 'report.md')
	json_path := os.join_path(dir, 'results.json')
	os.write_file(report_path, make_report(120.0, 200.0).replace('128x128  | 4.0 | 40.0\n',
		'')) or { panic(err) }
	assert check_report(report_path, false, json_path) == 2
	assert !os.exists(json_path)
}

fn test_json_rejects_mismatched_stats_checksums() {
	dir := temp_dir('matmul_perf_stat_chk')
	defer {
		os.rmdir_all(dir) or {}
	}
	report_path := os.join_path(dir, 'report.md')
	json_path := os.join_path(dir, 'results.json')
	report := make_report(120.0, 200.0).replace('numpy_sum | 100000 | 0.5 | checksum=500.0',
		'numpy_sum | 100000 | 0.5 | checksum=600.0')
	os.write_file(report_path, report) or { panic(err) }
	assert check_report(report_path, false, json_path) == 2
	assert !os.exists(json_path)
}

fn test_json_rejects_mismatched_tanh_checksums() {
	dir := temp_dir('matmul_perf_tanh_chk')
	defer {
		os.rmdir_all(dir) or {}
	}
	report_path := os.join_path(dir, 'report.md')
	json_path := os.join_path(dir, 'results.json')
	report := make_report(120.0, 200.0).replace('numpy_tanh | 100000 | 0.5 | checksum=100.0',
		'numpy_tanh | 100000 | 0.5 | checksum=200.0')
	os.write_file(report_path, report) or { panic(err) }
	assert check_report(report_path, false, json_path) == 2
	assert !os.exists(json_path)
}

fn test_json_rejects_non_finite_svd_timings() {
	dir := temp_dir('matmul_perf_nonfin')
	defer {
		os.rmdir_all(dir) or {}
	}
	report_path := os.join_path(dir, 'report.md')
	json_path := os.join_path(dir, 'results.json')
	report := make_report(120.0, 200.0).replace('16x16    | 1.0 | 10.0\n', '16x16    | 1e309 | 10.0\n')
	os.write_file(report_path, report) or { panic(err) }
	assert check_report(report_path, false, json_path) == 2
	assert !os.exists(json_path)
}
