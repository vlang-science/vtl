#!/usr/bin/env -S v run

// Audit public V declarations for immediate `//` documentation comments.

import os

const public_kinds = ['fn', 'struct', 'interface', 'enum', 'type', 'const']
const default_excludes = [
	'examples/**',
	'benchmarks/**',
	'**/*_test.v',
	'**/spv*.v',
	'**/_cfun*.v',
	'**/_ctypes*.v',
	'**/*.c.v',
]

struct MissingDoc {
	path        string
	line        int
	kind        string
	declaration string
}

fn match_segment(pattern string, text string) bool {
	return match_segment_at(pattern, 0, text, 0)
}

fn match_segment_at(pat string, pi int, txt string, ti int) bool {
	if pi == pat.len {
		return ti == txt.len
	}
	if pat[pi] == `*` {
		for idx := ti; idx <= txt.len; idx++ {
			if match_segment_at(pat, pi + 1, txt, idx) {
				return true
			}
		}
		return false
	}
	if ti < txt.len && (pat[pi] == `?` || pat[pi] == txt[ti]) {
		return match_segment_at(pat, pi + 1, txt, ti + 1)
	}
	return false
}

fn match_parts(pat_parts []string, pi int, path_parts []string, si int) bool {
	if pi == pat_parts.len {
		return si == path_parts.len
	}
	if pat_parts[pi] == '**' {
		for idx := si; idx <= path_parts.len; idx++ {
			if match_parts(pat_parts, pi + 1, path_parts, idx) {
				return true
			}
		}
		return false
	}
	if si < path_parts.len && match_segment(pat_parts[pi], path_parts[si]) {
		return match_parts(pat_parts, pi + 1, path_parts, si + 1)
	}
	return false
}

fn path_matches(rel string, pattern string) bool {
	rel_norm := rel.replace('\\', '/').trim_left('./')
	pat_norm := pattern.replace('\\', '/').trim_left('./')
	if pat_norm == '' {
		return false
	}
	path_parts := rel_norm.split('/')
	pat_parts := pat_norm.split('/')
	// Python Path.match anchors patterns containing '**' or matching from the right.
	if pat_parts.len <= path_parts.len && !pat_norm.contains('**') {
		offset := path_parts.len - pat_parts.len
		return match_parts(pat_parts, 0, path_parts[offset..], 0)
	}
	return match_parts(pat_parts, 0, path_parts, 0)
}

fn is_excluded(rel string, patterns []string) bool {
	for pattern in patterns {
		if path_matches(rel, pattern) {
			return true
		}
	}
	return false
}

fn declaration_kind(line string) string {
	stripped := line.trim_left(' \t')
	if !stripped.starts_with('pub ') {
		return ''
	}
	rest := stripped[4..].trim_left(' \t')
	for kind in public_kinds {
		if rest == kind || rest.starts_with(kind + ' ') {
			return kind
		}
	}
	return ''
}

fn git_files(root string) ![]string {
	prev := os.getwd()
	os.chdir(root)!
	defer {
		os.chdir(prev) or {}
	}
	res := os.exec(['git', 'ls-files', '*.v'])
	if res.exit_code != 0 {
		return error('git ls-files failed: ${res.output}')
	}
	mut files := []string{}
	for line in res.output.split_into_lines() {
		if line.len > 0 {
			files << line
		}
	}
	return files
}

fn audit(root string, include []string, excludes []string) ![]MissingDoc {
	mut missing := []MissingDoc{}
	files := git_files(root)!
	for rel in files {
		if include.len > 0 {
			mut included := false
			for pat in include {
				if path_matches(rel, pat) {
					included = true
					break
				}
			}
			if !included {
				continue
			}
		}
		if is_excluded(rel, excludes) {
			continue
		}
		content := os.read_file(os.join_path(root, rel)) or { continue }
		lines := content.split_into_lines()
		for idx, line in lines {
			kind := declaration_kind(line)
			if kind == '' {
				continue
			}
			mut prev_idx := idx - 1
			for prev_idx >= 0 && lines[prev_idx].trim_left(' \t').starts_with('@[') {
				prev_idx--
			}
			prev := if prev_idx >= 0 { lines[prev_idx].trim_left(' \t') } else { '' }
			if prev.starts_with('//') {
				continue
			}
			missing << MissingDoc{
				path:        rel
				line:        idx + 1
				kind:        kind
				declaration: line.trim_space()
			}
		}
	}
	return missing
}

fn print_usage() {
	println('usage: audit_public_docs.vsh [--root ROOT] [--include GLOB] [--exclude GLOB] [--summary]')
	println('')
	println('Audit public V declarations for immediate `//` documentation comments.')
}

fn main() {
	mut root := '.'
	mut include := []string{}
	mut excludes := default_excludes.clone()
	mut summary := false

	args := os.args[1..]
	mut i := 0
	for i < args.len {
		arg := args[i]
		match arg {
			'-h', '--help' {
				print_usage()
				return
			}
			'--summary' {
				summary = true
				i++
			}
			'--root' {
				if i + 1 >= args.len {
					eprintln('error: --root requires an argument')
					exit(2)
				}
				root = args[i + 1]
				i += 2
			}
			'--include' {
				if i + 1 >= args.len {
					eprintln('error: --include requires an argument')
					exit(2)
				}
				include << args[i + 1]
				i += 2
			}
			'--exclude' {
				if i + 1 >= args.len {
					eprintln('error: --exclude requires an argument')
					exit(2)
				}
				excludes << args[i + 1]
				i += 2
			}
			else {
				eprintln('error: unrecognized argument: ${arg}')
				exit(2)
			}
		}
	}

	abs_root := os.abs_path(root)
	missing := audit(abs_root, include, excludes) or {
		eprintln('error: ${err}')
		exit(1)
	}

	if summary {
		println('missing_public_docs=${missing.len}')
	} else {
		for item in missing {
			println('${item.path}:${item.line}: ${item.kind}: ${item.declaration}')
		}
		println('\nMissing public docs: ${missing.len}')
	}
	if missing.len > 0 {
		exit(1)
	}
}
