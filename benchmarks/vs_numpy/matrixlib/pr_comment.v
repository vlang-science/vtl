module matrixlib

import os

pub const max_comment_chars = 60_000

// bounded_comment returns report unchanged when within GitHub's PR comment limit,
// or truncates at a line boundary with a link to the full workflow run.
pub fn bounded_comment(report string, workflow_url string) !string {
	notice := "\n\n> The benchmark report was truncated to fit GitHub's comment size limit. [View the complete report and logs](${workflow_url}).\n"
	if report.len <= max_comment_chars {
		return report
	}
	if notice.len >= max_comment_chars {
		return error('workflow URL is too long to prepare a benchmark comment')
	}
	mut prefix := report[..max_comment_chars - notice.len]
	if last_nl := prefix.last_index('\n') {
		prefix = prefix[..last_nl + 1]
	}
	return prefix + notice
}

// prepare_comment_file reads report_path, bounds it using GitHub Actions env vars, and writes comment_path.
pub fn prepare_comment_file(report_path string, comment_path string) int {
	server_url := os.getenv_opt('GITHUB_SERVER_URL') or {
		eprintln('cannot prepare benchmark PR comment: missing GITHUB_SERVER_URL')
		return 2
	}
	repo := os.getenv_opt('GITHUB_REPOSITORY') or {
		eprintln('cannot prepare benchmark PR comment: missing GITHUB_REPOSITORY')
		return 2
	}
	run_id := os.getenv_opt('GITHUB_RUN_ID') or {
		eprintln('cannot prepare benchmark PR comment: missing GITHUB_RUN_ID')
		return 2
	}
	workflow_url := '${server_url}/${repo}/actions/runs/${run_id}'
	report := os.read_file(report_path) or {
		eprintln('cannot prepare benchmark PR comment: ${err}')
		return 2
	}
	comment := bounded_comment(report, workflow_url) or {
		eprintln('cannot prepare benchmark PR comment: ${err}')
		return 2
	}
	os.write_file(comment_path, comment) or {
		eprintln('cannot prepare benchmark PR comment: ${err}')
		return 2
	}
	return 0
}
