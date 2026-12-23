module matrixlib

import os
import time

fn test_short_report_is_unchanged() {
	report := '# Benchmark results\n\nAll done.\n'
	got := bounded_comment(report, 'https://example.test/run/1') or { panic(err) }
	assert got == report
}

fn test_long_report_is_truncated_at_a_line_boundary_with_run_link() {
	report := 'benchmark output\n'.repeat(max_comment_chars / 10)
	workflow_url := 'https://github.com/vlang-science/vtl/actions/runs/123'
	comment := bounded_comment(report, workflow_url) or { panic(err) }
	assert comment.len <= max_comment_chars
	assert comment.contains('truncated')
	assert comment.contains(workflow_url)
	assert comment.ends_with('\n')
}

fn test_prepare_comment_file_writes_report_with_github_run_link() {
	dir := os.join_path(os.temp_dir(), 'pr_comment_test_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	report_path := os.join_path(dir, 'report.md')
	comment_path := os.join_path(dir, 'comment.md')
	report := 'benchmark output\n'.repeat(max_comment_chars / 10)
	os.write_file(report_path, report) or { panic(err) }

	prev_server := os.getenv_opt('GITHUB_SERVER_URL') or { '' }
	prev_repo := os.getenv_opt('GITHUB_REPOSITORY') or { '' }
	prev_run := os.getenv_opt('GITHUB_RUN_ID') or { '' }
	os.setenv('GITHUB_SERVER_URL', 'https://github.com', true)
	os.setenv('GITHUB_REPOSITORY', 'vlang-science/vtl', true)
	os.setenv('GITHUB_RUN_ID', '123', true)
	defer {
		if prev_server == '' {
			os.unsetenv('GITHUB_SERVER_URL')
		} else {
			os.setenv('GITHUB_SERVER_URL', prev_server, true)
		}
		if prev_repo == '' {
			os.unsetenv('GITHUB_REPOSITORY')
		} else {
			os.setenv('GITHUB_REPOSITORY', prev_repo, true)
		}
		if prev_run == '' {
			os.unsetenv('GITHUB_RUN_ID')
		} else {
			os.setenv('GITHUB_RUN_ID', prev_run, true)
		}
	}

	assert prepare_comment_file(report_path, comment_path) == 0
	comment := os.read_file(comment_path) or { panic(err) }
	assert comment.len <= max_comment_chars
	assert comment.contains('https://github.com/vlang-science/vtl/actions/runs/123')
	assert os.read_file(report_path) or { panic(err) } == report
}
