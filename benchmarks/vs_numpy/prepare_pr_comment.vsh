#!/usr/bin/env -S v run

// Prepare a bounded copy of the benchmark report for a GitHub PR comment.

import matrixlib
import os

fn main() {
	if os.args.len != 3 {
		eprintln('usage: ${os.base(os.args[0])} REPORT.md COMMENT.md')
		exit(2)
	}
	exit(matrixlib.prepare_comment_file(os.args[1], os.args[2]))
}
