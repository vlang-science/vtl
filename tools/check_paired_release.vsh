#!/usr/bin/env -S v run

// Validate that a VTL candidate and its exact VSL dependency form a release pair.

import os
import paired_release

fn print_usage() {
	println('usage: check_paired_release.vsh --vtl-tag TAG [--vtl-manifest PATH] [--vsl-manifest PATH] [--github-output PATH]')
}

fn main() {
	mut vtl_tag := ''
	mut vtl_manifest := 'v.mod'
	mut vsl_manifest := ''
	mut github_output := ''

	args := os.args[1..]
	mut i := 0
	for i < args.len {
		arg := args[i]
		match arg {
			'-h', '--help' {
				print_usage()
				return
			}
			'--vtl-tag' {
				if i + 1 >= args.len {
					eprintln('error: --vtl-tag requires an argument')
					exit(2)
				}
				vtl_tag = args[i + 1]
				i += 2
			}
			'--vtl-manifest' {
				if i + 1 >= args.len {
					eprintln('error: --vtl-manifest requires an argument')
					exit(2)
				}
				vtl_manifest = args[i + 1]
				i += 2
			}
			'--vsl-manifest' {
				if i + 1 >= args.len {
					eprintln('error: --vsl-manifest requires an argument')
					exit(2)
				}
				vsl_manifest = args[i + 1]
				i += 2
			}
			'--github-output' {
				if i + 1 >= args.len {
					eprintln('error: --github-output requires an argument')
					exit(2)
				}
				github_output = args[i + 1]
				i += 2
			}
			else {
				eprintln('error: unrecognized argument: ${arg}')
				exit(2)
			}
		}
	}

	if vtl_tag == '' {
		eprintln('error: --vtl-tag is required')
		exit(2)
	}

	vtl_contents := os.read_file(vtl_manifest) or {
		eprintln('paired release validation failed: ${err}')
		exit(1)
	}
	vsl_contents := if vsl_manifest != '' {
		?string(os.read_file(vsl_manifest) or {
			eprintln('paired release validation failed: ${err}')
			exit(1)
		})
	} else {
		none
	}

	vsl_tag := paired_release.validate_pair(vtl_contents, vtl_tag, vsl_contents) or {
		eprintln('paired release validation failed: ${err}')
		exit(1)
	}

	if github_output != '' {
		existing := os.read_file(github_output) or { '' }
		os.write_file(github_output, existing + 'vsl_tag=${vsl_tag}\n') or {
			eprintln('paired release validation failed: ${err}')
			exit(1)
		}
	}
	println('VTL ${vtl_tag} pairs with VSL ${vsl_tag}')
}
