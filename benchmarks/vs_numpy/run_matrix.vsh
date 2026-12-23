#!/usr/bin/env -S v run

// Single entry point for the reproducible VTL benchmark matrix (#729, #771).

import flag
import matrixlib
import os
import time
import x.json2

fn main() {
	here := os.abs_path(os.dir(@FILE))
	default_python := os.find_abs_path_of_executable('python3') or { 'python3' }

	mut fp := flag.new_flag_parser(os.args)
	fp.application('run_matrix.vsh')
	fp.description('Single entry point for the reproducible VTL benchmark matrix (#729, #771).')
	fp.skip_executable()
	fp.limit_free_args(0, 0) or {}

	out_dir := fp.string('out-dir', 0, 'benchmark-matrix', 'directory for JSON/Markdown')
	build_dir := fp.string('build-dir', 0, '', 'where -prod binaries go (default OUT/bin)')
	mut v_command := fp.string('v-command', 0, os.getenv_opt('VTL_BENCH_V') or { 'v' },
		'V launcher, e.g. v or ~/.cache/vlanes/vrun v')
	cc := fp.string('cc', 0, os.getenv_opt('VTL_BENCH_CC') or { 'gcc' }, 'C compiler')
	python := fp.string('python', 0, default_python, 'Python used for baselines')
	mut reps := fp.int('reps', 0, 3, 'recorded executions per driver')
	mut warmup_runs := fp.int('warmup-runs', 0, 1, 'discarded executions per driver')
	threads := fp.int('threads', 0, 2, 'thread count pinned for drivers')
	run_timeout := fp.int('run-timeout', 0, 900, 'per-run timeout in seconds')
	only := fp.string('only', 0, '', 'comma list of benchmark names to run')
	reuse_binaries := fp.bool('reuse-binaries', 0, false, 'skip compilation when binary already exists')
	quick := fp.bool('quick', 0, false, '--reps 1 --warmup-runs 0')
	help := fp.bool('help', `h`, false, 'display this help and exit')

	if help {
		println(fp.usage())
		return
	}
	_ := fp.finalize() or {
		eprintln('error: ${err}')
		exit(2)
	}

	if quick {
		reps = 1
		warmup_runs = 0
	}
	if reps < 1 || warmup_runs < 0 {
		eprintln('error: --reps must be >= 1 and --warmup-runs >= 0')
		exit(2)
	}

	os.mkdir_all(out_dir) or {
		eprintln('failed to create out dir ${out_dir}: ${err}')
		exit(1)
	}
	actual_build_dir := if build_dir != '' { build_dir } else { os.join_path(out_dir, 'bin') }
	if v_command.starts_with('~/') {
		v_command = os.join_path(os.home_dir(), v_command[2..])
	}
	v_cmd_parts := v_command.fields()

	caps := matrixlib.detect_capabilities(python)
	np_cap := (caps['numpy'] or { map[string]json2.Any{} }).clone()
	np_avail := np_cap['available'] or { json2.Any(false) }
	if !(np_avail is bool && np_avail) {
		eprintln('numpy is required for the matrix')
		exit(2)
	}

	mut runner := matrixlib.MatrixRunner{
		here:           here
		v_command:      v_cmd_parts
		build_dir:      actual_build_dir
		cc:             cc
		python:         python
		threads:        threads
		reps:           reps
		warmup_runs:    warmup_runs
		run_timeout:    run_timeout
		reuse_binaries: reuse_binaries
		caps:           caps
	}

	wanted := only.split(',').filter(it != '')
	mut benchmarks := []json2.Any{}
	mut skipped := []json2.Any{}
	for group in matrixlib.all_groups() {
		if wanted.len > 0 && group.benchmark !in wanted {
			continue
		}
		eprintln('[group] ${group.benchmark} (${group.backend}) vs ${group.baseline}')
		record, group_skips := matrixlib.build_group(group, mut runner)
		if rec := record {
			benchmarks << json2.Any(rec)
		}
		for s in group_skips {
			skipped << json2.Any(s)
		}
	}

	gpu_notes := [
		['cuda', 'cpu-gemm',
			'CUDA GEMM driver (matmul_bench.v -d cuda) is not wired into the matrix yet; tracked in #729'],
		['vulkan', 'cpu-gemm',
			'Vulkan GEMM driver (vulkan_matmul_bench.v) is not wired into the matrix yet; tracked in #729'],
	]
	for note in gpu_notes {
		if wanted.len == 0 || note[1] in wanted {
			mut prov := map[string]json2.Any{}
			if cdev := caps['cuda_device'] {
				prov['cuda_device'] = json2.Any(cdev)
			}
			skipped << json2.Any({
				'benchmark':  json2.Any(note[1])
				'backend':    json2.Any(note[0])
				'side':       json2.Any('vtl')
				'status':     json2.Any('skipped')
				'reason':     json2.Any(note[2])
				'provenance': json2.Any(prov)
			})
		}
	}

	payload := {
		'schema_version': json2.Any(matrixlib.matrix_schema_version)
		'generated_utc':  json2.Any(time.utc().format_rfc3339())
		'environment':    json2.Any(matrixlib.capture_environment(caps, v_cmd_parts, cc, threads))
		'method':         json2.Any({
			'warmup_runs': json2.Any(warmup_runs)
			'reps':        json2.Any(reps)
			'threads':     json2.Any(threads)
			'build':       json2.Any('v -no-parallel -cc ${cc} -prod (compiled before any timed execution)')
		})
		'benchmarks':     json2.Any(benchmarks)
		'skipped':        json2.Any(skipped)
	}

	json_text := json2.encode(json2.Any(payload), prettify: true) + '\n'
	os.write_file(os.join_path(out_dir, 'results.json'), json_text) or {
		eprintln('failed to write results.json: ${err}')
		exit(1)
	}
	table := matrixlib.markdown(payload)
	os.write_file(os.join_path(out_dir, 'results.md'), table) or {
		eprintln('failed to write results.md: ${err}')
		exit(1)
	}
	print(table)

	mut failures := 0
	for b_any in benchmarks {
		results := (b_any.as_map()['results'] or { json2.Any([]json2.Any{}) }).as_array()
		for r_any in results {
			if (r_any.as_map()['correctness_status'] or { json2.null }).str() == 'fail' {
				failures++
			}
		}
	}
	mut hard := 0
	for s_any in skipped {
		if (s_any.as_map()['status'] or { json2.null }).str() == 'failed' {
			hard++
		}
	}
	if failures > 0 || hard > 0 {
		eprintln('${failures} checksum failures, ${hard} failed drivers')
		exit(1)
	}
}
