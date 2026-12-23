module paired_release

import regex

fn is_valid_version(version string) bool {
	mut re := regex.regex_opt(r'^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.\-]+)?(\+[0-9A-Za-z.\-]+)?$') or {
		return false
	}
	return re.matches_string(version)
}

// strip_comments removes V-style line and block comments without altering quoted manifest values.
pub fn strip_comments(contents string) !string {
	mut cleaned := []u8{cap: contents.len}
	mut quote := u8(0)
	mut escaped := false
	mut block_comment_depth := 0
	mut index := 0

	for index < contents.len {
		ch := contents[index]
		next_ch := if index + 1 < contents.len { contents[index + 1] } else { u8(0) }
		if block_comment_depth > 0 {
			if ch == `*` && next_ch == `/` {
				cleaned << ` `
				cleaned << ` `
				index += 2
				block_comment_depth--
				continue
			}
			if ch == `/` && next_ch == `*` {
				cleaned << ` `
				cleaned << ` `
				index += 2
				block_comment_depth++
				continue
			}
			cleaned << if ch == `\n` { `\n` } else { ` ` }
			index++
			continue
		}
		if quote != 0 {
			cleaned << ch
			if escaped {
				escaped = false
			} else if ch == `\\` {
				escaped = true
			} else if ch == quote {
				quote = 0
			}
			index++
			continue
		}
		if ch == `'` || ch == `"` {
			quote = ch
			cleaned << ch
			index++
			continue
		}
		if ch == `/` && next_ch == `/` {
			for index < contents.len && contents[index] != `\n` {
				cleaned << ` `
				index++
			}
			continue
		}
		if ch == `/` && next_ch == `*` {
			cleaned << ` `
			cleaned << ` `
			index += 2
			block_comment_depth = 1
			continue
		}
		cleaned << ch
		index++
	}
	if block_comment_depth > 0 {
		return error('manifest contains an unterminated block comment')
	}
	return cleaned.bytestr()
}

fn extract_quoted_string(s string) ?string {
	trimmed := s.trim_space()
	if trimmed.len < 2 {
		return none
	}
	q := trimmed[0]
	if (q != `'` && q != `"`) || trimmed[trimmed.len - 1] != q {
		return none
	}
	inner := trimmed[1..trimmed.len - 1]
	if inner.contains(q.ascii_str()) {
		return none
	}
	return inner
}

fn extract_quoted_entries(body string) []string {
	mut entries := []string{}
	mut idx := 0
	for idx < body.len {
		ch := body[idx]
		if ch == `'` || ch == `"` {
			q := ch
			start := idx + 1
			idx++
			for idx < body.len && body[idx] != q {
				idx++
			}
			if idx < body.len {
				entries << body[start..idx]
				idx++
			}
			continue
		}
		idx++
	}
	return entries
}

// parse_manifest parses a v.mod manifest and returns its (version, dependencies).
pub fn parse_manifest(raw_contents string, label string) !(string, []string) {
	contents := strip_comments(raw_contents)!
	mut versions := []string{}
	for line in contents.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('version') {
			rest := trimmed['version'.len..].trim_left(' \t')
			if rest.starts_with(':') {
				val := rest[1..].trim_space()
				if q := extract_quoted_string(val) {
					versions << q
				}
			}
		}
	}
	if versions.len != 1 {
		return error('${label}: expected exactly one quoted version field')
	}
	version := versions[0]
	if !is_valid_version(version) {
		return error("${label}: invalid module version '${version}'")
	}

	mut dep_blocks := []string{}
	lines := contents.split_into_lines()
	mut li := 0
	for li < lines.len {
		trimmed := lines[li].trim_space()
		if trimmed.starts_with('dependencies') {
			rest := trimmed['dependencies'.len..].trim_left(' \t')
			if rest.starts_with(':') {
				after_colon := rest[1..].trim_left(' \t')
				if after_colon.starts_with('[') {
					mut combined := after_colon[1..]
					for !combined.contains(']') && li + 1 < lines.len {
						li++
						combined += '\n' + lines[li]
					}
					if combined.contains(']') {
						dep_blocks << combined.all_before(']')
					}
				}
			}
		}
		li++
	}
	if dep_blocks.len > 1 {
		return error('${label}: expected at most one dependencies field')
	}
	mut entries := []string{}
	if dep_blocks.len == 1 {
		entries = extract_quoted_entries(dep_blocks[0])
	}
	return version, entries
}

// validate_pair validates that a VTL manifest, candidate tag, and optional VSL manifest form a matching release pair.
pub fn validate_pair(vtl_contents string, vtl_tag string, vsl_contents ?string) !string {
	vtl_version, vtl_dependencies := parse_manifest(vtl_contents, 'VTL manifest')!
	expected_tag := 'v${vtl_version}'
	if vtl_tag != expected_tag {
		return error("VTL tag '${vtl_tag}' must match its manifest version (${expected_tag})")
	}

	mut vsl_dependencies := []string{}
	for dep in vtl_dependencies {
		if dep.starts_with('vsl@') {
			vsl_dependencies << dep
		}
	}
	if vsl_dependencies.len != 1 {
		return error('VTL manifest must declare exactly one versioned VSL dependency')
	}
	expected_dependency := 'vsl@${vtl_tag}'
	legacy_dependency := 'vsl@${vtl_version}'
	if vsl_dependencies[0] !in [expected_dependency, legacy_dependency] {
		return error("VTL dependency '${vsl_dependencies[0]}' must be '${expected_dependency}' (legacy manifests may use '${legacy_dependency}')")
	}

	if vsl_text := vsl_contents {
		vsl_version, _ := parse_manifest(vsl_text, 'VSL manifest')!
		if vsl_version != vtl_version {
			return error("VSL manifest version '${vsl_version}' must match VTL version '${vtl_version}'")
		}
	}
	return expected_tag
}
