#!/usr/bin/env -S v run

// Fail the PR benchmark job when optimized VTL GEMM is over 3x slower.

import matrixlib
import os

fn main() {
	args := os.args[1..]
	mut annotate := false
	mut json_path := ''
	mut report_path := ''
	mut i := 0
	for i < args.len {
		arg := args[i]
		if arg == '--annotate' && !annotate {
			annotate = true
			i++
		} else if arg == '--json-out' && json_path == '' && i + 1 < args.len {
			json_path = args[i + 1]
			i += 2
		} else if report_path == '' && !arg.starts_with('-') {
			report_path = arg
			i++
		} else {
			report_path = ''
			break
		}
	}
	if report_path == '' || i != args.len {
		eprintln('usage: ${os.base(os.args[0])} [--annotate] [--json-out RESULTS.json] REPORT.md')
		exit(2)
	}
	exit(matrixlib.check_report(report_path, annotate, json_path))
}
