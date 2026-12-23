module matrixlib

import math
import x.json2

const pair_text = 'vtl | device=cpu | dtype=float64 | backend=pure-V
source | op | size | median_ms | stddev_ms | checksum
vtl | sum | 100000 | 0.0100 | 0.0010 | 500500.0000
vtl | gemm | 128x128 | 0.2000 | 0.0100 | 307.382288
vtl | mlp_train_step | 32x128-64-64-32 | 1.2000 | 0.2000 | -0.666213
vtl | dataload_permuted | 16384x64 b256 | 22.0000 | 1.0000 | 62.898910
'

fn approx(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn make_test_runner(caps map[string]map[string]json2.Any) MatrixRunner {
	return MatrixRunner{
		here:        '.'
		v_command:   ['v']
		build_dir:   '/nonexistent'
		cc:          'gcc'
		python:      'python3'
		threads:     2
		reps:        2
		warmup_runs: 0
		run_timeout: 5
		caps:        caps
	}
}

fn seed_run(mut runner MatrixRunner, key string, outputs []string) {
	spec := find_run_spec(key) or { panic('missing run spec ${key}') }
	runner.results[key] = RunResult{
		spec:    spec
		status:  'ok'
		outputs: outputs
	}
}

fn find_group(benchmark string, backend string) Group {
	for g in all_groups() {
		if g.benchmark == benchmark && g.backend == backend {
			return g
		}
	}
	panic('missing group ${benchmark} ${backend}')
}

fn test_inline_parser_reads_checksum_on_next_line() {
	text := 'vtl maximum 1048576 f32 | 0.957 ms\nchecksum: 169131123\n'
	cases := parse_inline(text, 'vtl')
	assert cases.len == 1
	c := cases[0]
	assert c.operation == 'maximum'
	assert c.dtype == 'f32'
	assert c.shape == [1048576]
	assert approx(c.ms, 0.957, 1e-12)
	assert c.has_checksum && c.checksum == 169131123.0
}

fn test_inline_parser_reads_same_line_checksum() {
	text := 'numpy cumsum 1048576 f64 | 2.866 ms | checksum 274515906518.400024\n'
	cases := parse_inline(text, 'numpy')
	assert cases.len == 1
	assert approx(cases[0].checksum, 274515906518.400024, 1e-6)
}

fn test_pair_parser_keeps_op_and_size() {
	cases := parse_pair(pair_text, 'vtl')
	assert cases.map(it.operation) == ['sum', 'gemm', 'mlp_train_step', 'dataload_permuted']
	assert cases[2].shape == [32, 128]
	assert approx(cases[0].stddev_ms, 0.001, 1e-12)
}

fn test_gemm_pair_matches_numpy_key() {
	vtl_cases := gemm_from_pair(pair_text)
	np_cases := gemm_numpy('numpy gemm 128x128 | 0.604 ms | 6.941 GFLOPS | 307.382288\n')
	assert vtl_cases.len == 1 && np_cases.len == 1
	assert vtl_cases[0].key() == np_cases[0].key()
}

fn test_fft_parser_converts_microseconds() {
	text := 'VTL real f64 rfft forward transform\nlayout,size,iterations,samples,median_us,min_us,max_us,max_abs_error,checksum\ncontiguous,256,100,7,1.540,1.0,3.5,2.4e-13,512.000000\nVTL real f32-input rfft\nlayout,size\nstrided,256,100,7,2.000,1.0,3.5,2.7e-06,512.000001\n'
	f64_cases := parse_fft(text, 'f64', 0) or { panic(err) }
	f32_cases := parse_fft(text, 'f32', 1) or { panic(err) }
	assert f64_cases.len == 1 && f32_cases.len == 1
	assert approx(f64_cases[0].ms, 0.00154, 1e-12)
	assert f32_cases[0].operation == 'rfft_strided'
	assert f32_cases[0].dtype == 'f32'
}

fn test_median_and_spread_over_runs() {
	runs := [
		[Case{ operation: 'sum', dtype: 'f64', shape: [10], ms: 3.0, has_checksum: true, checksum: 1.0 }],
		[Case{ operation: 'sum', dtype: 'f64', shape: [10], ms: 1.0, has_checksum: true, checksum: 1.0 }],
		[Case{ operation: 'sum', dtype: 'f64', shape: [10], ms: 2.0, has_checksum: true, checksum: 1.0 }],
	]
	entries := aggregate(runs) or { panic(err) }
	assert entries.len == 1
	stats := stats_of(entries[0].ms)
	assert stats.median_ms == 2.0
	assert stats.min_ms == 1.0
	assert stats.max_ms == 3.0
	assert approx(stats.rel_spread, 1.0, 1e-12)
}

fn test_rejects_missing_case_and_bad_time() {
	mut failed_missing := false
	aggregate([
		[Case{ operation: 'a', dtype: 'f64', shape: [1], ms: 1.0, has_checksum: true, checksum: 1.0 }],
		[]Case{},
	]) or {
		failed_missing = true
	}
	assert failed_missing

	mut failed_zero := false
	aggregate([[Case{ operation: 'a', dtype: 'f64', shape: [1], ms: 0.0, has_checksum: true, checksum: 1.0 }]]) or {
		failed_zero = true
	}
	assert failed_zero
}

fn test_checksum_mismatch_fails_closed() {
	mut runner := make_test_runner({
		'numpy': {
			'available': json2.Any(true)
		}
	})
	seed_run(mut runner, 'v_ptp', ['vtl ptp 8 f64 | 1.0 ms\nchecksum: 2000\n',
		'vtl ptp 8 f64 | 1.0 ms\nchecksum: 2000\n'])
	seed_run(mut runner, 'py_ptp', ['numpy ptp 8 f64 | 2.0 ms\nchecksum: 2001\n',
		'numpy ptp 8 f64 | 2.0 ms\nchecksum: 2001\n'])
	record, skipped := build_group(find_group('ptp', 'pure-v'), mut runner)
	assert skipped.len == 0
	rec := (record or { panic('expected record') }).clone()
	res := (rec['results'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (res['correctness_status'] or { json2.null }).str() == 'fail'
	assert approx((res['numpy_over_vtl'] or { json2.Any(0.0) }).f64(), 2.0, 1e-12)
}

fn test_missing_torch_keeps_vtl_side_and_records_skip() {
	mut runner := make_test_runner({
		'numpy': {
			'available': json2.Any(true)
		}
		'torch': {
			'available': json2.Any(false)
			'reason':    json2.Any('no torch')
		}
	})
	seed_run(mut runner, 'v_pair_purev', [pair_text, pair_text])
	record, skipped := build_group(find_group('pytorch-pair', 'pure-v'), mut runner)
	rec := (record or { panic('expected partial record') }).clone()
	assert (rec['status'] or { json2.null }).str() == 'partial'
	results := (rec['results'] or { json2.Any([]json2.Any{}) }).as_array()
	assert results.len == 4
	for r_any in results {
		rmap := r_any.as_map()
		assert (rmap['baseline_status'] or { json2.null }).str() == 'skipped'
		assert 'pytorch_median_ms' !in rmap
	}
	assert (skipped[0]['status'] or { json2.null }).str() == 'skipped'
	assert (skipped[0]['side'] or { json2.null }).str() == 'pytorch'
	assert (skipped[0]['reason'] or { json2.null }).str().contains('torch')
}

fn test_unavailable_vtl_backend_is_skipped_not_faked() {
	mut runner := make_test_runner({
		'numpy':   {
			'available': json2.Any(true)
		}
		'lapacke': {
			'available': json2.Any(false)
			'reason':    json2.Any('none')
		}
	})
	record, skipped := build_group(find_group('reduced-svd', 'lapacke'), mut runner)
	assert record == none
	assert (skipped[0]['status'] or { json2.null }).str() == 'skipped'
	assert (skipped[0]['side'] or { json2.null }).str() == 'vtl'
}

fn test_statistical_validation_for_distinct_rng_streams() {
	mut runner := make_test_runner({
		'numpy': {
			'available': json2.Any(true)
		}
	})
	vtl_out := 'hypergeometric | 100000 samples (population) | 4.0 | 7 samples\nchecksum: 174648\n'
	base_out := 'NumPy hypergeometric mean: 9.0 ms\nchecksum: 174692\n'
	seed_run(mut runner, 'v_hypergeometric', [vtl_out, vtl_out])
	seed_run(mut runner, 'py_hypergeometric', [base_out, base_out])
	record, _ := build_group(find_group('hypergeometric', 'pure-v'), mut runner)
	rec := (record or { panic('expected record') }).clone()
	res := (rec['results'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (res['correctness_status'] or { json2.null }).str() == 'pass'
	assert (res['checksum_validation'] or { json2.null }).str() == 'statistical'
}

fn test_table_lists_skips() {
	payload := {
		'schema_version': json2.Any(3)
		'generated_utc':  json2.Any('x')
		'environment':    json2.Any({
			'os':                json2.Any('o')
			'machine':           json2.Any('m')
			'logical_cpu_count': json2.Any(1)
			'v_version':         json2.Any('v')
			'c_compiler':        json2.Any('gcc')
			'numpy_version':     json2.Any('2')
			'torch_version':     json2.null
		})
		'method':         json2.Any({
			'warmup_runs': json2.Any(0)
			'reps':        json2.Any(1)
			'threads':     json2.Any(2)
		})
		'benchmarks':     json2.Any([]json2.Any{})
		'skipped':        json2.Any([
			json2.Any({
				'benchmark': json2.Any('b')
				'backend':   json2.Any('cuda')
				'side':      json2.Any('vtl')
				'status':    json2.Any('skipped')
				'reason':    json2.Any('not wired | yet')
			}),
		])
	}
	table := markdown(payload)
	assert table.contains('PyTorch: not installed')
	assert table.contains('not wired / yet')
}
