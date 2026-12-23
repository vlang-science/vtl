#!/usr/bin/env -S v run

// Validate that a VTL candidate and its exact VSL dependency form a release pair.

import flag
import os
import paired_release

fn main() {
	mut fp := flag.new_flag_parser(os.args)
	fp.application('check_paired_release.vsh')
	fp.description('Validate that a VTL candidate and its exact VSL dependency form a release pair.')
	fp.skip_executable()
	fp.limit_free_args(0, 0) or {}

	vtl_tag := fp.string('vtl-tag', 0, '', 'VTL candidate tag, e.g. v1.2.3')
	vtl_manifest := fp.string('vtl-manifest', 0, 'v.mod', 'Path to VTL manifest')
	vsl_manifest := fp.string('vsl-manifest', 0, '', 'Validate the checked-out VSL manifest')
	github_output := fp.string('github-output', 0, '', 'Write the resolved tag as a workflow output')
	help := fp.bool('help', `h`, false, 'display this help and exit')

	if help {
		println(fp.usage())
		return
	}
	_ := fp.finalize() or {
		eprintln('error: ${err}')
		exit(2)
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
