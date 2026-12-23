#!/usr/bin/env -S v run

// Fail the PR benchmark job when optimized VTL GEMM is over 3x slower.

import flag
import matrixlib
import os

fn main() {
	mut fp := flag.new_flag_parser(os.args)
	fp.application('check_matmul_perf.vsh')
	fp.description('Fail the PR benchmark job when optimized VTL GEMM is over 3x slower.')
	fp.skip_executable()
	fp.limit_free_args(1, 1) or {}

	annotate := fp.bool('annotate', 0, false, 'append summary table to report')
	json_path := fp.string('json-out', 0, '', 'write JSON results here')
	help := fp.bool('help', `h`, false, 'display this help and exit')
	if help {
		println(fp.usage())
		return
	}
	rest := fp.finalize() or {
		eprintln('usage: ${os.base(os.args[0])} [--annotate] [--json-out RESULTS.json] REPORT.md')
		exit(2)
	}
	exit(matrixlib.check_report(rest[0], annotate, json_path))
}
