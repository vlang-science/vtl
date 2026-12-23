#!/usr/bin/env -S v run

// Single entry point for the reproducible VTL benchmark matrix (#729, #771).

import matrixlib
import os
import time
import x.json2

fn print_usage() {
	println('usage: run_matrix.vsh [--out-dir DIR] [--build-dir DIR] [--v-command CMD] [--cc CC] [--python PY] [--reps N] [--warmup-runs N] [--threads N] [--run-timeout S] [--only LIST] [--reuse-binaries] [--quick]')
}

fn main() {
	here := os.abs_path(os.dir(@FILE))
	mut out_dir := 'benchmark-matrix'
	mut build_dir := ''
	mut v_command := os.getenv_opt('VTL_BENCH_V') or { 'v' }
	mut cc := os.getenv_opt('VTL_BENCH_CC') or { 'gcc' }
	mut python := os.find_abs_path_of_executable('python3') or { 'python3' }
	mut reps := 3
	mut warmup_runs := 1
	mut threads := 2
	mut run_timeout := 900
	mut only := ''
	mut reuse_binaries := false
	mut quick := false

	args := os.args[1..]
	mut i := 0
	for i < args.len {
		arg := args[i]
		match arg {
			'-h', '--help' {
				print_usage()
				return
			}
			'--reuse-binaries' {
				reuse_binaries = true
				i++
			}
			'--quick' {
				quick = true
				i++
			}
			'--out-dir' {
				if i + 1 >= args.len {
					eprintln('error: --out-dir requires an argument')
					exit(2)
				}
				out_dir = args[i + 1]
				i += 2
			}
			'--build-dir' {
				if i + 1 >= args.len {
					eprintln('error: --build-dir requires an argument')
					exit(2)
				}
				build_dir = args[i + 1]
				i += 2
			}
			'--v-command' {
				if i + 1 >= args.len {
					eprintln('error: --v-command requires an argument')
					exit(2)
				}
				v_command = args[i + 1]
				i += 2
			}
			'--cc' {
				if i + 1 >= args.len {
					eprintln('error: --cc requires an argument')
					exit(2)
				}
				cc = args[i + 1]
				i += 2
			}
			'--python' {
				if i + 1 >= args.len {
					eprintln('error: --python requires an argument')
					exit(2)
				}
				python = args[i + 1]
				i += 2
			}
			'--reps' {
				if i + 1 >= args.len {
					eprintln('error: --reps requires an argument')
					exit(2)
				}
				reps = args[i + 1].int()
				i += 2
			}
			'--warmup-runs' {
				if i + 1 >= args.len {
					eprintln('error: --warmup-runs requires an argument')
					exit(2)
				}
				warmup_runs = args[i + 1].int()
				i += 2
			}
			'--threads' {
				if i + 1 >= args.len {
					eprintln('error: --threads requires an argument')
					exit(2)
				}
				threads = args[i + 1].int()
				i += 2
			}
			'--run-timeout' {
				if i + 1 >= args.len {
					eprintln('error: --run-timeout requires an argument')
					exit(2)
				}
				run_timeout = args[i + 1].int()
				i += 2
			}
			'--only' {
				if i + 1 >= args.len {
					eprintln('error: --only requires an argument')
					exit(2)
				}
				only = args[i + 1]
				i += 2
			}
			else {
				eprintln('error: unrecognized argument: ${arg}')
				exit(2)
			}
		}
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

	mut wanted := []string{}
	for name in only.split(',') {
		if name != '' {
			wanted << name
		}
	}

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
