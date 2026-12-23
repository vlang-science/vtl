module paired_release

const vtl_manifest = "Module {
    name: 'vtl'
    version: '0.2.0-beta.1'
    repo_url: 'https://github.com/vlang-science/vtl'
    dependencies: ['vsl@v0.2.0-beta.1']
}
"
const vsl_manifest = "Module {
    name: 'vsl'
    version: '0.2.0-beta.1'
}
"

fn assert_fails_with(manifest string, tag string, vsl ?string, substr string) {
	validate_pair(manifest, tag, vsl) or {
		assert err.msg().contains(substr), 'expected "${substr}" in "${err.msg()}"'
		return
	}
	assert false, 'expected validate_pair to fail with "${substr}"'
}

fn test_accepts_matching_candidate_pair() {
	res := validate_pair(vtl_manifest, 'v0.2.0-beta.1', vsl_manifest) or { panic(err) }
	assert res == 'v0.2.0-beta.1'
}

fn test_accepts_legacy_unprefixed_vsl_dependency_version() {
	manifest := vtl_manifest.replace('vsl@v0.2.0-beta.1', 'vsl@0.2.0-beta.1')
	res := validate_pair(manifest, 'v0.2.0-beta.1', vsl_manifest) or { panic(err) }
	assert res == 'v0.2.0-beta.1'
}

fn test_rejects_vsl_dependency_only_in_line_comment() {
	manifest := vtl_manifest.replace("dependencies: ['vsl@v0.2.0-beta.1']", "dependencies: [\n        // 'vsl@v0.2.0-beta.1'\n    ]")
	assert_fails_with(manifest, 'v0.2.0-beta.1', none, 'exactly one versioned VSL')
}

fn test_rejects_vsl_dependency_only_in_block_comment() {
	for comments in [
		"/* 'vsl@v0.2.0-beta.1' */",
		"/* outer /* nested */ 'vsl@v0.2.0-beta.1' */",
	] {
		manifest := vtl_manifest.replace("dependencies: ['vsl@v0.2.0-beta.1']", 'dependencies: [${comments}]')
		assert_fails_with(manifest, 'v0.2.0-beta.1', none, 'exactly one versioned VSL')
	}
}

fn test_rejects_version_field_only_in_comment() {
	manifest := vtl_manifest.replace("version: '0.2.0-beta.1'", "// version: '0.2.0-beta.1'")
	assert_fails_with(manifest, 'v0.2.0-beta.1', none, 'exactly one quoted version field')
}

fn test_rejects_vtl_tag_that_differs_from_manifest() {
	assert_fails_with(vtl_manifest, 'v0.2.0', vsl_manifest, 'must match its manifest version')
}

fn test_rejects_branch_or_unqualified_version_as_candidate_tag() {
	for candidate in ['feature/release', '0.2.0-beta.1', 'refs/heads/release'] {
		assert_fails_with(vtl_manifest, candidate, vsl_manifest, 'must match its manifest version')
	}
}

fn test_rejects_dependency_tag_that_differs_from_candidate() {
	manifest := vtl_manifest.replace("v0.2.0-beta.1']", "v0.2.0']")
	assert_fails_with(manifest, 'v0.2.0-beta.1', vsl_manifest, "must be 'vsl@v0.2.0-beta.1'")
}

fn test_rejects_vsl_manifest_version_mismatch() {
	manifest := vsl_manifest.replace('0.2.0-beta.1', '0.2.0')
	assert_fails_with(vtl_manifest, 'v0.2.0-beta.1', manifest, 'must match VTL version')
}

fn test_rejects_missing_or_ambiguous_vsl_dependency() {
	for manifest in [
		vtl_manifest.replace("dependencies: ['vsl@v0.2.0-beta.1']", 'dependencies: []'),
		vtl_manifest.replace("['vsl@v0.2.0-beta.1']", "['vsl@v0.2.0-beta.1', 'vsl@v0.2.0-beta.1']"),
	] {
		assert_fails_with(manifest, 'v0.2.0-beta.1', vsl_manifest, 'exactly one versioned VSL')
	}
}
