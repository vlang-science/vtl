module matrixlib

import math
import os
import strconv
import x.json2

pub const matrix_schema_version = 3

// Case represents one measured case from one execution of one driver.
pub struct Case {
pub:
	operation    string
	dtype        string
	shape        []int
	ms           f64
	has_checksum bool
	checksum     f64
	label        string
	has_stddev   bool
	stddev_ms    f64
}

// key returns a canonical string key uniquely identifying this case within a run.
pub fn (c Case) key() string {
	shape_str := c.shape.map(it.str()).join(',')
	return '${c.operation}|${c.dtype}|${shape_str}|${c.label}'
}

// case_name formats the human-readable case label for reports and JSON output.
pub fn case_name(c Case) string {
	if c.label != '' && c.label.starts_with(c.operation) {
		return c.label
	}
	size := c.shape.map(it.str()).join('x')
	mut parts := []string{}
	if c.operation != '' {
		parts << c.operation
	}
	tail := if c.label != '' { c.label } else { size }
	if tail != '' {
		parts << tail
	}
	return parts.join(' ')
}

fn dtype_in(text string, default_dt string) string {
	for tok in text.replace('|', ' ').replace(',', ' ').fields() {
		match tok {
			'f32', 'float32' { return 'f32' }
			'f64', 'float64' { return 'f64' }
			'i8', 'i16', 'i32', 'i64' { return tok }
			else {}
		}
	}
	return default_dt
}

fn is_digits_only(s string) bool {
	if s == '' {
		return false
	}
	for ch in s.bytes() {
		if ch < `0` || ch > `9` {
			return false
		}
	}
	return true
}

fn extract_nth_section(text string, marker string, nth int) !string {
	mut starts := []int{}
	mut pos := 0
	for {
		idx := text.index_after(marker, pos) or { break }
		starts << idx
		pos = idx + marker.len
	}
	if starts.len <= nth {
		return error("section '${marker}' #${nth} not found")
	}
	start := starts[nth]
	end := if nth + 1 < starts.len { starts[nth + 1] } else { text.len }
	return text[start..end]
}

fn parse_float(s string) ?f64 {
	v := strconv.atof64(s.trim_space()) or { return none }
	if !is_finite(v) {
		return none
	}
	return v
}

// parse_inline parses `<source> <label> | X ms [| checksum Y]` rows.
pub fn parse_inline(text string, source string) []Case {
	mut cases := []Case{}
	lines := text.split_into_lines()
	for idx, raw_line in lines {
		line := raw_line.trim_space()
		if !line.starts_with(source + ' ') {
			continue
		}
		parts := line.split('|')
		if parts.len < 2 || parts.len > 3 {
			continue
		}
		left := parts[0].trim_space()
		if left.len <= source.len + 1 {
			continue
		}
		label := left[source.len + 1..].trim_space()
		ms_str := parts[1].trim_space()
		if !ms_str.ends_with(' ms') {
			continue
		}
		ms := parse_float(ms_str[..ms_str.len - 3]) or { continue }

		mut has_chk := false
		mut chk := 0.0
		if parts.len == 3 {
			p2 := parts[2].trim_space()
			if p2.starts_with('checksum ') {
				if v := parse_float(p2['checksum '.len..]) {
					has_chk = true
					chk = v
				}
			}
		} else if idx + 1 < lines.len {
			next_trimmed := lines[idx + 1].trim_space()
			if next_trimmed.starts_with('checksum:') {
				if v := parse_float(next_trimmed['checksum:'.len..]) {
					has_chk = true
					chk = v
				}
			}
		}

		words := label.fields()
		mut shape := []int{}
		for w in words {
			if is_digits_only(w) {
				shape << w.int()
				break
			}
		}
		cases << Case{
			operation:    if words.len > 0 { words[0] } else { '' }
			dtype:        dtype_in(label, 'f64')
			shape:        shape
			ms:           ms
			has_checksum: has_chk
			checksum:     chk
			label:        label
		}
	}
	return cases
}

// parse_underscore parses `<source>_<op> | n | ms | checksum=Y` rows.
pub fn parse_underscore(text string, source string, operations []string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.split('|')
		if parts.len != 4 {
			continue
		}
		p0 := parts[0].trim_space()
		if !p0.starts_with(source + '_') {
			continue
		}
		op := p0[source.len + 1..]
		if op !in operations {
			continue
		}
		p1 := parts[1].trim_space()
		if !is_digits_only(p1) {
			continue
		}
		p3 := parts[3].trim_space()
		if !p3.starts_with('checksum=') {
			continue
		}
		ms := parse_float(parts[2]) or { continue }
		chk := parse_float(p3['checksum='.len..]) or { continue }
		cases << Case{
			operation:    op
			dtype:        'f64'
			shape:        [p1.int()]
			ms:           ms
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_variance_vtl parses `N | ms | checksum` rows from variance_bench.v.
pub fn parse_variance_vtl(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.split('|')
		if parts.len != 3 {
			continue
		}
		p0 := parts[0].trim_space()
		if !is_digits_only(p0) {
			continue
		}
		ms := parse_float(parts[1]) or { continue }
		chk := parse_float(parts[2]) or { continue }
		cases << Case{
			operation:    'variance'
			dtype:        'f64'
			shape:        [p0.int()]
			ms:           ms
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_svd parses `MxN | ms | checksum` rows from SVD drivers.
pub fn parse_svd(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.split('|')
		if parts.len != 3 {
			continue
		}
		dims := parts[0].trim_space().split('x')
		if dims.len != 2 || !is_digits_only(dims[0]) || !is_digits_only(dims[1]) {
			continue
		}
		ms := parse_float(parts[1]) or { continue }
		chk := parse_float(parts[2]) or { continue }
		cases << Case{
			operation:    'reduced_svd'
			dtype:        'f64'
			shape:        [dims[0].int(), dims[1].int()]
			ms:           ms
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_conv2d_vtl parses `conv2d[ f32] | label | ms | ...` followed by `Checksum: Y`.
pub fn parse_conv2d_vtl(text string) []Case {
	mut cases := []Case{}
	lines := text.split_into_lines()
	for idx, line in lines {
		if idx + 1 >= lines.len {
			continue
		}
		parts := line.split('|')
		if parts.len < 4 {
			continue
		}
		p0 := parts[0].trim_space()
		if p0 != 'conv2d' && p0 != 'conv2d f32' {
			continue
		}
		next_line := lines[idx + 1].trim_space()
		if !next_line.starts_with('Checksum:') {
			continue
		}
		ms := parse_float(parts[2]) or { continue }
		chk := parse_float(next_line['Checksum:'.len..]) or { continue }
		cases << Case{
			operation:    'conv2d'
			dtype:        if p0 == 'conv2d f32' { 'f32' } else { 'f64' }
			shape:        []int{}
			ms:           ms
			has_checksum: true
			checksum:     chk
			label:        parts[1].trim_space()
		}
	}
	return cases
}

// parse_conv2d_numpy parses `conv2d float(32|64) | label | ms | checksum` rows.
pub fn parse_conv2d_numpy(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.split('|')
		if parts.len != 4 {
			continue
		}
		p0 := parts[0].trim_space()
		dtype := match p0 {
			'conv2d float32' { 'f32' }
			'conv2d float64' { 'f64' }
			else { '' }
		}
		if dtype == '' {
			continue
		}
		ms := parse_float(parts[2]) or { continue }
		chk := parse_float(parts[3]) or { continue }
		cases << Case{
			operation:    'conv2d'
			dtype:        dtype
			shape:        []int{}
			ms:           ms
			has_checksum: true
			checksum:     chk
			label:        parts[1].trim_space()
		}
	}
	return cases
}

// parse_vector_norm_vtl parses `vector_norm_axes | N f64 | ms |` + `checksum: Y`.
pub fn parse_vector_norm_vtl(text string) []Case {
	mut n := 0
	mut ms := 0.0
	mut found_n := false
	mut chk := 0.0
	mut found_chk := false
	for line in text.split_into_lines() {
		if !found_n && line.contains('vector_norm_axes') {
			parts := line.split('|')
			if parts.len >= 3 {
				p1 := parts[1].trim_space()
				if p1.ends_with(' f64') {
					n_str := p1[..p1.len - 4].trim_space()
					if is_digits_only(n_str) {
						if v := parse_float(parts[2]) {
							n = n_str.int()
							ms = v
							found_n = true
						}
					}
				}
			}
		}
		trimmed := line.trim_space()
		if !found_chk && trimmed.starts_with('checksum:') {
			if v := parse_float(trimmed['checksum:'.len..]) {
				chk = v
				found_chk = true
			}
		}
	}
	if !found_n || !found_chk {
		return []Case{}
	}
	return [
		Case{
			operation:    'vector_norm'
			dtype:        'f64'
			shape:        [n]
			ms:           ms
			has_checksum: true
			checksum:     chk
		},
	]
}

// parse_vector_norm_numpy normalizes inline NumPy rows to operation `vector_norm`.
pub fn parse_vector_norm_numpy(text string) []Case {
	mut out := []Case{}
	for c in parse_inline(text, 'numpy') {
		out << Case{
			operation:    'vector_norm'
			dtype:        c.dtype
			shape:        c.shape
			ms:           c.ms
			has_checksum: c.has_checksum
			checksum:     c.checksum
		}
	}
	return out
}

// parse_hypergeometric_vtl parses hypergeometric VTL benchmark output.
pub fn parse_hypergeometric_vtl(text string) []Case {
	mut n := 0
	mut ms := 0.0
	mut found_n := false
	mut chk := 0.0
	mut found_chk := false
	for line in text.split_into_lines() {
		if !found_n && line.contains('hypergeometric') {
			parts := line.split('|')
			if parts.len >= 3 {
				words := parts[1].trim_space().fields()
				if words.len >= 2 && is_digits_only(words[0]) && words[1] == 'samples' {
					if v := parse_float(parts[2]) {
						n = words[0].int()
						ms = v
						found_n = true
					}
				}
			}
		}
		trimmed := line.trim_space()
		if !found_chk && trimmed.starts_with('checksum:') {
			if v := parse_float(trimmed['checksum:'.len..]) {
				chk = v
				found_chk = true
			}
		}
	}
	if !found_n || !found_chk {
		return []Case{}
	}
	return [
		Case{
			operation:    'hypergeometric'
			dtype:        'i64'
			shape:        [n]
			ms:           ms
			has_checksum: true
			checksum:     chk
		},
	]
}

// parse_hypergeometric_numpy parses hypergeometric NumPy benchmark output.
pub fn parse_hypergeometric_numpy(text string) []Case {
	mut ms := 0.0
	mut found_ms := false
	mut chk := 0.0
	mut found_chk := false
	marker := 'NumPy hypergeometric mean:'
	for line in text.split_into_lines() {
		if !found_ms && line.contains(marker) {
			after := line.all_after(marker).trim_space()
			if after.ends_with(' ms') {
				if v := parse_float(after[..after.len - 3]) {
					ms = v
					found_ms = true
				}
			}
		}
		trimmed := line.trim_space()
		if !found_chk && trimmed.starts_with('checksum:') {
			if v := parse_float(trimmed['checksum:'.len..]) {
				chk = v
				found_chk = true
			}
		}
	}
	if !found_ms || !found_chk {
		return []Case{}
	}
	return [
		Case{
			operation:    'hypergeometric'
			dtype:        'i64'
			shape:        [100_000]
			ms:           ms
			has_checksum: true
			checksum:     chk
		},
	]
}

fn is_op_ident(s string) bool {
	if s == '' || s[0] < `a` || s[0] > `z` {
		return false
	}
	for ch in s.bytes() {
		if !((ch >= `a` && ch <= `z`) || ch == `_` || ch == `-`) {
			return false
		}
	}
	return true
}

// parse_multi_dot parses `op | ms | checksum` rows.
pub fn parse_multi_dot(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.trim_space().split('|')
		if parts.len != 3 {
			continue
		}
		op := parts[0].trim_space()
		if !is_op_ident(op) {
			continue
		}
		ms := parse_float(parts[1]) or { continue }
		chk := parse_float(parts[2]) or { continue }
		cases << Case{
			operation:    op
			dtype:        'f64'
			shape:        [400, 40, 4000, 40]
			ms:           ms
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_quantile parses `name | N | ms | checksum` rows containing prefix (case-insensitive).
pub fn parse_quantile(text string, prefix_str string) []Case {
	mut cases := []Case{}
	low_prefix := prefix_str.to_lower()
	for line in text.split_into_lines() {
		parts := line.trim_space().split('|')
		if parts.len != 4 {
			continue
		}
		name := parts[0].trim_space()
		if name == '' || name.contains(' ') || !name.to_lower().contains(low_prefix) {
			continue
		}
		n_str := parts[1].trim_space()
		if !is_digits_only(n_str) {
			continue
		}
		ms := parse_float(parts[2]) or { continue }
		chk := parse_float(parts[3]) or { continue }
		cases << Case{
			operation:    'quantile'
			dtype:        'f64'
			shape:        [n_str.int()]
			ms:           ms
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_histogram2d parses `samples=N bins=BxC` + `median_ms=X weighted_checksum=Y`.
pub fn parse_histogram2d(text string) []Case {
	mut samples := 0
	mut bx := 0
	mut by := 0
	mut has_hdr := false
	mut ms := 0.0
	mut has_ms := false
	mut chk := 0.0
	mut has_chk := false
	for tok in text.fields() {
		if tok.starts_with('samples=') {
			val := tok['samples='.len..]
			if is_digits_only(val) {
				samples = val.int()
			}
		} else if tok.starts_with('bins=') {
			dims := tok['bins='.len..].split('x')
			if dims.len == 2 && is_digits_only(dims[0]) && is_digits_only(dims[1]) {
				bx = dims[0].int()
				by = dims[1].int()
				if samples > 0 {
					has_hdr = true
				}
			}
		} else if tok.starts_with('median_ms=') {
			if v := parse_float(tok['median_ms='.len..]) {
				ms = v
				has_ms = true
			}
		} else if tok.starts_with('weighted_checksum=') {
			if v := parse_float(tok['weighted_checksum='.len..]) {
				chk = v
				has_chk = true
			}
		}
	}
	if !has_hdr || !has_ms || !has_chk {
		return []Case{}
	}
	return [
		Case{
			operation:    'histogram2d'
			dtype:        'f64'
			shape:        [samples, bx, by]
			ms:           ms
			has_checksum: true
			checksum:     chk
		},
	]
}

// parse_fft parses the nth `rfft`/`FFT` section of CSV output.
pub fn parse_fft(text string, dtype string, nth int) ![]Case {
	marker := if text.contains('rfft') { 'rfft' } else { 'FFT' }
	chunk := extract_nth_section(text, marker, nth)!
	mut cases := []Case{}
	for line in chunk.split_into_lines() {
		parts := line.trim_space().split(',')
		if parts.len == 9 && parts[0] in ['contiguous', 'strided'] {
			size := parts[1].int()
			med_us := parse_float(parts[4]) or { continue }
			chk := parse_float(parts[8]) or { continue }
			cases << Case{
				operation:    'rfft_' + parts[0]
				dtype:        dtype
				shape:        [size]
				ms:           med_us / 1000.0
				has_checksum: true
				checksum:     chk
			}
		}
	}
	return cases
}

// parse_bce parses `<name> | X ms` followed by `checksum: Y`.
pub fn parse_bce(text string) []Case {
	mut cases := []Case{}
	lines := text.split_into_lines()
	for idx, line in lines {
		parts := line.split('|')
		if parts.len < 2 {
			continue
		}
		tail := parts[parts.len - 1].trim_space()
		if !tail.ends_with(' ms') {
			continue
		}
		ms := parse_float(tail[..tail.len - 3]) or { continue }
		mut has_chk := false
		mut chk := 0.0
		if idx + 1 < lines.len {
			next_trimmed := lines[idx + 1].trim_space()
			if next_trimmed.starts_with('checksum:') {
				if v := parse_float(next_trimmed['checksum:'.len..]) {
					has_chk = true
					chk = v
				}
			}
		}
		cases << Case{
			operation:    'bce_with_logits'
			dtype:        'f64'
			shape:        []int{}
			ms:           ms
			has_checksum: has_chk
			checksum:     chk
		}
	}
	return cases
}

// parse_histogram2d_density parses `(current_)median_ms=` and `(current_)weighted_checksum=` rows.
pub fn parse_histogram2d_density(text string) []Case {
	mut cases := []Case{}
	mut bins := []int{}
	mut has_med := false
	mut median := 0.0
	for line in text.split_into_lines() {
		for tok in line.fields() {
			if tok.starts_with('bins=') {
				dims := tok['bins='.len..].split('x')
				if dims.len == 2 && is_digits_only(dims[0]) && is_digits_only(dims[1]) {
					bins = [dims[0].int(), dims[1].int()]
				}
			} else if tok.starts_with('median_ms=') {
				if v := parse_float(tok['median_ms='.len..]) {
					median = v
					has_med = true
				}
			} else if tok.starts_with('current_median_ms=') {
				if v := parse_float(tok['current_median_ms='.len..]) {
					median = v
					has_med = true
				}
			} else if tok.starts_with('weighted_checksum=') && has_med {
				if c := parse_float(tok['weighted_checksum='.len..]) {
					cases << Case{
						operation:    'histogram2d_density'
						dtype:        'f64'
						shape:        bins.clone()
						ms:           median
						has_checksum: true
						checksum:     c
					}
					has_med = false
				}
			} else if tok.starts_with('current_weighted_checksum=') && has_med {
				if c := parse_float(tok['current_weighted_checksum='.len..]) {
					cases << Case{
						operation:    'histogram2d_density'
						dtype:        'f64'
						shape:        bins.clone()
						ms:           median
						has_checksum: true
						checksum:     c
					}
					has_med = false
				}
			}
		}
	}
	return cases
}

// parse_cfft_f32 parses `layout,size,...,median_us,...,checksum` rows.
pub fn parse_cfft_f32(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.trim_space().split(',')
		if parts.len != 9 || parts[0] !in ['contiguous', 'strided'] {
			continue
		}
		if !is_digits_only(parts[1]) {
			continue
		}
		size := parts[1].int()
		med_us := parse_float(parts[4]) or { continue }
		chk := parse_float(parts[8]) or { continue }
		cases << Case{
			operation:    'cfft_' + parts[0]
			dtype:        'f32'
			shape:        [size]
			ms:           med_us / 1000.0
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_fft_nd parses `transform,shape,...,median_us,...,checksum` rows.
pub fn parse_fft_nd(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		parts := line.trim_space().split(',')
		if parts.len != 9 || parts[0] == 'transform' {
			continue
		}
		dims := parts[1].split('x')
		mut shape := []int{cap: dims.len}
		mut valid_shape := true
		for d in dims {
			if !is_digits_only(d) {
				valid_shape = false
				break
			}
			shape << d.int()
		}
		if !valid_shape {
			continue
		}
		med_us := parse_float(parts[4]) or { continue }
		chk := parse_float(parts[8]) or { continue }
		dtype := if parts[0].ends_with('_f32') { 'f32' } else { 'f64' }
		cases << Case{
			operation:    parts[0]
			dtype:        dtype
			shape:        shape
			ms:           med_us / 1000.0
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// parse_tanh_backward parses `elements=N median_ms=X checksum=Y` rows.
pub fn parse_tanh_backward(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		mut el := 0
		mut has_el := false
		mut ms := 0.0
		mut has_ms := false
		mut chk := 0.0
		mut has_chk := false
		for tok in line.fields() {
			if tok.starts_with('elements=') && is_digits_only(tok['elements='.len..]) {
				el = tok['elements='.len..].int()
				has_el = true
			} else if tok.starts_with('median_ms=') {
				if v := parse_float(tok['median_ms='.len..]) {
					ms = v
					has_ms = true
				}
			} else if tok.starts_with('checksum=') {
				if v := parse_float(tok['checksum='.len..]) {
					chk = v
					has_chk = true
				}
			}
		}
		if has_el && has_ms && has_chk {
			cases << Case{
				operation:    'tanh_backward'
				dtype:        'f64'
				shape:        [el]
				ms:           ms
				has_checksum: true
				checksum:     chk
			}
		}
	}
	return cases
}

// parse_unary_gates parses `op=NAME elements=N median_ms=X checksum=Y` rows.
pub fn parse_unary_gates(text string) []Case {
	mut cases := []Case{}
	for line in text.split_into_lines() {
		mut op := ''
		mut el := 0
		mut has_el := false
		mut ms := 0.0
		mut has_ms := false
		mut chk := 0.0
		mut has_chk := false
		for tok in line.fields() {
			if tok.starts_with('op=') {
				op = tok['op='.len..]
			} else if tok.starts_with('elements=') && is_digits_only(tok['elements='.len..]) {
				el = tok['elements='.len..].int()
				has_el = true
			} else if tok.starts_with('median_ms=') {
				if v := parse_float(tok['median_ms='.len..]) {
					ms = v
					has_ms = true
				}
			} else if tok.starts_with('checksum=') {
				if v := parse_float(tok['checksum='.len..]) {
					chk = v
					has_chk = true
				}
			}
		}
		if op != '' && has_el && has_ms && has_chk {
			cases << Case{
				operation:    op
				dtype:        'f64'
				shape:        [el]
				ms:           ms
				has_checksum: true
				checksum:     chk
			}
		}
	}
	return cases
}

fn leading_digits_list(s string, max_count int) []int {
	mut res := []int{}
	mut cur := ''
	for ch in s.bytes() {
		if ch >= `0` && ch <= `9` {
			cur += ch.ascii_str()
		} else if cur != '' {
			res << cur.int()
			cur = ''
			if res.len >= max_count {
				return res
			}
		}
	}
	if cur != '' && res.len < max_count {
		res << cur.int()
	}
	return res
}

// parse_pair parses `source | op | size | median_ms | stddev_ms | checksum` rows.
pub fn parse_pair(text string, source string) []Case {
	mut cases := []Case{}
	for raw_line in text.split_into_lines() {
		parts := raw_line.trim_space().split('|')
		if parts.len != 6 {
			continue
		}
		if parts[0].trim_space() != source {
			continue
		}
		op := parts[1].trim_space()
		size := parts[2].trim_space()
		ms := parse_float(parts[3]) or { continue }
		sd := parse_float(parts[4]) or { continue }
		chk := parse_float(parts[5]) or { continue }
		head_size := size.split(' ')[0].split('-')[0]
		digits := leading_digits_list(head_size, 2)
		cases << Case{
			operation:    op
			dtype:        'f64'
			shape:        digits
			ms:           ms
			has_checksum: true
			checksum:     chk
			label:        size
			has_stddev:   true
			stddev_ms:    sd
		}
	}
	return cases
}

// gemm_from_pair extracts `gemm` cases from VTL matched pair driver output.
pub fn gemm_from_pair(text string) []Case {
	mut out := []Case{}
	for c in parse_pair(text, 'vtl') {
		if c.operation == 'gemm' && c.shape.len >= 1 {
			out << Case{
				operation:    'gemm'
				dtype:        'f64'
				shape:        [c.shape[0], c.shape[0]]
				ms:           c.ms
				has_checksum: c.has_checksum
				checksum:     c.checksum
				has_stddev:   c.has_stddev
				stddev_ms:    c.stddev_ms
			}
		}
	}
	return out
}

// gemm_numpy parses `numpy gemm MxN | X ms | Y GFLOPS | checksum` rows.
pub fn gemm_numpy(text string) []Case {
	mut cases := []Case{}
	for raw_line in text.split_into_lines() {
		parts := raw_line.trim_space().split('|')
		if parts.len != 4 {
			continue
		}
		p0 := parts[0].trim_space()
		if !p0.starts_with('numpy gemm ') {
			continue
		}
		dims := p0['numpy gemm '.len..].trim_space().split('x')
		if dims.len != 2 || !is_digits_only(dims[0]) || !is_digits_only(dims[1]) {
			continue
		}
		p1 := parts[1].trim_space()
		if !p1.ends_with(' ms') {
			continue
		}
		p2 := parts[2].trim_space()
		if !p2.ends_with(' GFLOPS') {
			continue
		}
		ms := parse_float(p1[..p1.len - 3]) or { continue }
		_ := parse_float(p2[..p2.len - ' GFLOPS'.len]) or { continue }
		chk := parse_float(parts[3]) or { continue }
		cases << Case{
			operation:    'gemm'
			dtype:        'f64'
			shape:        [dims[0].int(), dims[1].int()]
			ms:           ms
			has_checksum: true
			checksum:     chk
		}
	}
	return cases
}

// --------------------------------------------------------------------------
// Workload registry
// --------------------------------------------------------------------------

pub struct RunSpec {
pub:
	key      string
	kind     string // 'v' or 'py'
	source   string
	flags    []string
	requires []string
	args     []string
}

pub struct Group {
pub:
	benchmark       string
	baseline        string
	vtl_run         string
	base_run        string
	vtl_parser      string
	base_parser     string
	rtol            f64    = 1e-8
	backend         string = 'pure-v'
	note            string
	has_statistical bool
	stat_expected   f64
	stat_tolerance  f64
}

pub fn all_runs() []RunSpec {
	cblas := ['-d', 'vsl_blas_cblas']
	return [
		RunSpec{
			key:    'v_pair_purev'
			kind:   'v'
			source: 'pytorch_pair_bench.v'
		},
		RunSpec{
			key:      'v_pair_cblas'
			kind:     'v'
			source:   'pytorch_pair_bench.v'
			flags:    cblas
			requires: ['cblas']
		},
		RunSpec{
			key:      'py_matmul'
			kind:     'py'
			source:   'numpy_matmul_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:      'py_pytorch_pair'
			kind:     'py'
			source:   'pytorch_pair_baseline.py'
			args:     ['all']
			requires: ['torch']
		},
		RunSpec{
			key:    'v_stats'
			kind:   'v'
			source: 'stats_bench.v'
		},
		RunSpec{
			key:      'py_stats'
			kind:     'py'
			source:   'numpy_stats_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_tanh'
			kind:   'v'
			source: 'tanh_bench.v'
		},
		RunSpec{
			key:      'py_tanh'
			kind:     'py'
			source:   'numpy_tanh_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_variance'
			kind:   'v'
			source: 'variance_bench.v'
		},
		RunSpec{
			key:    'v_svd_purev'
			kind:   'v'
			source: 'svd_bench.v'
		},
		RunSpec{
			key:      'v_svd_lapacke'
			kind:     'v'
			source:   'svd_bench.v'
			flags:    ['-d', 'vsl_lapack_lapacke']
			requires: ['lapacke']
		},
		RunSpec{
			key:      'py_svd'
			kind:     'py'
			source:   'numpy_svd_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_conv2d'
			kind:   'v'
			source: 'conv2d_bench.v'
		},
		RunSpec{
			key:      'py_conv2d'
			kind:     'py'
			source:   'numpy_conv2d_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_cumulative'
			kind:   'v'
			source: 'cumulative_bench.v'
		},
		RunSpec{
			key:      'py_cumulative'
			kind:     'py'
			source:   'numpy_cumulative_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_extrema'
			kind:   'v'
			source: 'extrema_bench.v'
		},
		RunSpec{
			key:      'py_extrema'
			kind:     'py'
			source:   'numpy_extrema_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_promoted_remainder'
			kind:   'v'
			source: 'promoted_remainder_bench.v'
		},
		RunSpec{
			key:      'py_promoted_remainder'
			kind:     'py'
			source:   'numpy_promoted_remainder_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_ptp'
			kind:   'v'
			source: 'ptp_bench.v'
		},
		RunSpec{
			key:      'py_ptp'
			kind:     'py'
			source:   'numpy_ptp_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_putmask'
			kind:   'v'
			source: 'putmask_bench.v'
		},
		RunSpec{
			key:      'py_putmask'
			kind:     'py'
			source:   'numpy_putmask_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_vector_norm'
			kind:   'v'
			source: 'vector_norm_bench.v'
		},
		RunSpec{
			key:      'py_vector_norm'
			kind:     'py'
			source:   'numpy_vector_norm_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_quantile'
			kind:   'v'
			source: 'quantile_select_bench.v'
		},
		RunSpec{
			key:      'py_quantile'
			kind:     'py'
			source:   'numpy_quantile_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_multi_dot'
			kind:   'v'
			source: 'multi_dot_bench.v'
		},
		RunSpec{
			key:      'py_multi_dot'
			kind:     'py'
			source:   'numpy_multi_dot_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_histogram2d'
			kind:   'v'
			source: 'histogram2d_bench.v'
		},
		RunSpec{
			key:      'py_histogram2d'
			kind:     'py'
			source:   'numpy_histogram2d_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_hypergeometric'
			kind:   'v'
			source: 'hypergeometric_bench.v'
		},
		RunSpec{
			key:      'py_hypergeometric'
			kind:     'py'
			source:   'numpy_hypergeometric_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_fft'
			kind:   'v'
			source: 'fft_bench.v'
		},
		RunSpec{
			key:      'py_fft'
			kind:     'py'
			source:   'numpy_fft_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_fft_complex_f32'
			kind:   'v'
			source: 'fft_complex_f32_bench.v'
		},
		RunSpec{
			key:      'py_fft_complex_f32'
			kind:     'py'
			source:   'numpy_fft_complex_f32_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_bce'
			kind:   'v'
			source: 'bce_bench.v'
		},
		RunSpec{
			key:      'py_bce'
			kind:     'py'
			source:   'numpy_bce_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_histogram2d_density'
			kind:   'v'
			source: 'histogram2d_density_bench.v'
		},
		RunSpec{
			key:      'py_histogram2d_density'
			kind:     'py'
			source:   'numpy_histogram2d_density_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_fft_nd'
			kind:   'v'
			source: 'fft_nd_bench.v'
		},
		RunSpec{
			key:      'py_fft_nd'
			kind:     'py'
			source:   'numpy_fft_nd_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_autograd_tanh_backward'
			kind:   'v'
			source: 'autograd_tanh_backward_bench.v'
		},
		RunSpec{
			key:      'py_autograd_tanh_backward'
			kind:     'py'
			source:   'numpy_autograd_tanh_backward_baseline.py'
			requires: ['numpy']
		},
		RunSpec{
			key:    'v_autograd_unary_gates'
			kind:   'v'
			source: 'autograd_unary_gates_backward_bench.v'
		},
		RunSpec{
			key:      'py_autograd_unary_gates'
			kind:     'py'
			source:   'numpy_autograd_unary_gates_baseline.py'
			requires: ['numpy']
		},
	]
}

pub fn find_run_spec(key string) ?RunSpec {
	for r in all_runs() {
		if r.key == key {
			return r
		}
	}
	return none
}

pub fn all_groups() []Group {
	return [
		Group{
			benchmark:   'cpu-gemm'
			baseline:    'numpy'
			vtl_run:     'v_pair_purev'
			base_run:    'py_matmul'
			vtl_parser:  'gemm_from_pair'
			base_parser: 'gemm_numpy'
			rtol:        1e-8
			backend:     'pure-v'
			note:        'f64 128/256/512; VTL checksum comes from the matched pair driver'
		},
		Group{
			benchmark:   'cpu-gemm'
			baseline:    'numpy'
			vtl_run:     'v_pair_cblas'
			base_run:    'py_matmul'
			vtl_parser:  'gemm_from_pair'
			base_parser: 'gemm_numpy'
			rtol:        1e-8
			backend:     'cblas'
		},
		Group{
			benchmark:   'contiguous-statistics'
			baseline:    'numpy'
			vtl_run:     'v_stats'
			base_run:    'py_stats'
			vtl_parser:  'stats_vtl'
			base_parser: 'stats_numpy'
			rtol:        1e-8
		},
		Group{
			benchmark:   'contiguous-variance'
			baseline:    'numpy'
			vtl_run:     'v_variance'
			base_run:    'py_stats'
			vtl_parser:  'variance_vtl'
			base_parser: 'variance_numpy'
			rtol:        1e-4
			note:        'NumPy driver prints checksums with 4 decimals'
		},
		Group{
			benchmark:   'contiguous-tanh'
			baseline:    'numpy'
			vtl_run:     'v_tanh'
			base_run:    'py_tanh'
			vtl_parser:  'tanh_vtl'
			base_parser: 'tanh_numpy'
			rtol:        1e-4
		},
		Group{
			benchmark:   'reduced-svd'
			baseline:    'numpy'
			vtl_run:     'v_svd_purev'
			base_run:    'py_svd'
			vtl_parser:  'svd'
			base_parser: 'svd'
			rtol:        1e-6
			backend:     'pure-v'
		},
		Group{
			benchmark:   'reduced-svd'
			baseline:    'numpy'
			vtl_run:     'v_svd_lapacke'
			base_run:    'py_svd'
			vtl_parser:  'svd'
			base_parser: 'svd'
			rtol:        1e-6
			backend:     'lapacke'
		},
		Group{
			benchmark:   'conv2d'
			baseline:    'numpy'
			vtl_run:     'v_conv2d'
			base_run:    'py_conv2d'
			vtl_parser:  'conv2d_vtl'
			base_parser: 'conv2d_numpy'
			rtol:        1e-6
		},
		Group{
			benchmark:   'cumulative'
			baseline:    'numpy'
			vtl_run:     'v_cumulative'
			base_run:    'py_cumulative'
			vtl_parser:  'inline_vtl'
			base_parser: 'inline_numpy'
			rtol:        1e-9
		},
		Group{
			benchmark:   'extrema'
			baseline:    'numpy'
			vtl_run:     'v_extrema'
			base_run:    'py_extrema'
			vtl_parser:  'inline_vtl'
			base_parser: 'inline_numpy'
			rtol:        0.0
		},
		Group{
			benchmark:   'promoted-remainder'
			baseline:    'numpy'
			vtl_run:     'v_promoted_remainder'
			base_run:    'py_promoted_remainder'
			vtl_parser:  'inline_vtl'
			base_parser: 'inline_numpy'
			rtol:        0.0
		},
		Group{
			benchmark:   'ptp'
			baseline:    'numpy'
			vtl_run:     'v_ptp'
			base_run:    'py_ptp'
			vtl_parser:  'inline_vtl'
			base_parser: 'inline_numpy'
			rtol:        0.0
		},
		Group{
			benchmark:   'putmask'
			baseline:    'numpy'
			vtl_run:     'v_putmask'
			base_run:    'py_putmask'
			vtl_parser:  'inline_vtl'
			base_parser: 'inline_numpy'
			rtol:        1e-9
		},
		Group{
			benchmark:   'vector-norm'
			baseline:    'numpy'
			vtl_run:     'v_vector_norm'
			base_run:    'py_vector_norm'
			vtl_parser:  'vector_norm_vtl'
			base_parser: 'vector_norm_numpy'
			rtol:        1e-9
		},
		Group{
			benchmark:   'quantile'
			baseline:    'numpy'
			vtl_run:     'v_quantile'
			base_run:    'py_quantile'
			vtl_parser:  'quantile_vtl'
			base_parser: 'quantile_numpy'
			rtol:        1e-6
		},
		Group{
			benchmark:   'multi-dot'
			baseline:    'numpy'
			vtl_run:     'v_multi_dot'
			base_run:    'py_multi_dot'
			vtl_parser:  'multi_dot'
			base_parser: 'multi_dot'
			rtol:        1e-9
		},
		Group{
			benchmark:   'histogram2d'
			baseline:    'numpy'
			vtl_run:     'v_histogram2d'
			base_run:    'py_histogram2d'
			vtl_parser:  'histogram2d'
			base_parser: 'histogram2d'
			rtol:        0.0
		},
		Group{
			benchmark:       'hypergeometric'
			baseline:        'numpy'
			vtl_run:         'v_hypergeometric'
			base_run:        'py_hypergeometric'
			vtl_parser:      'hypergeometric_vtl'
			base_parser:     'hypergeometric_numpy'
			has_statistical: true
			stat_expected:   7.0 * 25_000.0
			stat_tolerance:  1250.0
			note:            'VTL and NumPy use different RNG streams; checksums are validated statistically'
		},
		Group{
			benchmark:   'fft-rfft'
			baseline:    'numpy'
			vtl_run:     'v_fft'
			base_run:    'py_fft'
			vtl_parser:  'fft_f64_0'
			base_parser: 'fft_f64_0'
			rtol:        1e-9
			note:        'f64 real FFT, contiguous and strided'
		},
		Group{
			benchmark:   'fft-rfft-f32'
			baseline:    'numpy'
			vtl_run:     'v_fft'
			base_run:    'py_fft'
			vtl_parser:  'fft_f32_1'
			base_parser: 'fft_f32_1'
			rtol:        1e-4
		},
		Group{
			benchmark:   'fft-cfft-f32'
			baseline:    'numpy'
			vtl_run:     'v_fft_complex_f32'
			base_run:    'py_fft_complex_f32'
			vtl_parser:  'cfft_f32'
			base_parser: 'cfft_f32'
			rtol:        1e-4
			note:        'complex64 FFT; NumPy promotes to complex128 for the baseline'
		},
		Group{
			benchmark:   'bce-with-logits'
			baseline:    'numpy'
			vtl_run:     'v_bce'
			base_run:    'py_bce'
			vtl_parser:  'bce'
			base_parser: 'bce'
			rtol:        1e-9
		},
		Group{
			benchmark:   'histogram2d-density'
			baseline:    'numpy'
			vtl_run:     'v_histogram2d_density'
			base_run:    'py_histogram2d_density'
			vtl_parser:  'histogram2d_density'
			base_parser: 'histogram2d_density'
			rtol:        1e-9
		},
		Group{
			benchmark:   'fft-nd'
			baseline:    'numpy'
			vtl_run:     'v_fft_nd'
			base_run:    'py_fft_nd'
			vtl_parser:  'fft_nd'
			base_parser: 'fft_nd'
			rtol:        1e-4
		},
		Group{
			benchmark:   'autograd-tanh-backward'
			baseline:    'numpy'
			vtl_run:     'v_autograd_tanh_backward'
			base_run:    'py_autograd_tanh_backward'
			vtl_parser:  'tanh_backward'
			base_parser: 'tanh_backward'
			rtol:        1e-9
		},
		Group{
			benchmark:   'autograd-unary-gates'
			baseline:    'numpy'
			vtl_run:     'v_autograd_unary_gates'
			base_run:    'py_autograd_unary_gates'
			vtl_parser:  'unary_gates'
			base_parser: 'unary_gates'
			rtol:        1e-9
		},
		Group{
			benchmark:   'pytorch-pair'
			baseline:    'pytorch'
			vtl_run:     'v_pair_purev'
			base_run:    'py_pytorch_pair'
			vtl_parser:  'pair_vtl'
			base_parser: 'pair_pytorch'
			rtol:        1e-6
			backend:     'pure-v'
			note:        'sum/mean/tanh/gemm plus mlp_train_step and dataload cases'
		},
		Group{
			benchmark:   'pytorch-pair'
			baseline:    'pytorch'
			vtl_run:     'v_pair_cblas'
			base_run:    'py_pytorch_pair'
			vtl_parser:  'pair_vtl'
			base_parser: 'pair_pytorch'
			rtol:        1e-6
			backend:     'cblas'
		},
	]
}

fn dispatch_parser(parser_id string, text string) ![]Case {
	return match parser_id {
		'gemm_from_pair' { gemm_from_pair(text) }
		'gemm_numpy' { gemm_numpy(text) }
		'stats_vtl' { parse_underscore(text, 'vtl', ['sum', 'mean']) }
		'stats_numpy' { parse_underscore(text, 'numpy', ['sum', 'mean']) }
		'variance_vtl' { parse_variance_vtl(text) }
		'variance_numpy' { parse_underscore(text, 'numpy', ['variance']) }
		'tanh_vtl' { parse_underscore(text, 'vtl', ['tanh']) }
		'tanh_numpy' { parse_underscore(text, 'numpy', ['tanh']) }
		'svd' { parse_svd(text) }
		'conv2d_vtl' { parse_conv2d_vtl(text) }
		'conv2d_numpy' { parse_conv2d_numpy(text) }
		'inline_vtl' { parse_inline(text, 'vtl') }
		'inline_numpy' { parse_inline(text, 'numpy') }
		'vector_norm_vtl' { parse_vector_norm_vtl(text) }
		'vector_norm_numpy' { parse_vector_norm_numpy(text) }
		'quantile_vtl' { parse_quantile(text, 'vtl_select') }
		'quantile_numpy' { parse_quantile(text, 'numpy') }
		'multi_dot' { parse_multi_dot(text) }
		'histogram2d' { parse_histogram2d(text) }
		'hypergeometric_vtl' { parse_hypergeometric_vtl(text) }
		'hypergeometric_numpy' { parse_hypergeometric_numpy(text) }
		'fft_f64_0' { parse_fft(text, 'f64', 0)! }
		'fft_f32_1' { parse_fft(text, 'f32', 1)! }
		'cfft_f32' { parse_cfft_f32(text) }
		'bce' { parse_bce(text) }
		'histogram2d_density' { parse_histogram2d_density(text) }
		'fft_nd' { parse_fft_nd(text) }
		'tanh_backward' { parse_tanh_backward(text) }
		'unary_gates' { parse_unary_gates(text) }
		'pair_vtl' { parse_pair(text, 'vtl') }
		'pair_pytorch' { parse_pair(text, 'pytorch') }
		else { error('unknown parser ${parser_id}') }
	}
}

// --------------------------------------------------------------------------
// Capability detection & execution
// --------------------------------------------------------------------------

fn run_quiet(command []string) (int, string) {
	if command.len == 0 {
		return 127, ''
	}
	res := os.exec(command)
	return res.exit_code, res.output.trim_space()
}

fn probe_python_module(python string, name string) map[string]json2.Any {
	import_code := 'import ${name}; print(getattr(${name}, "__version__", "unknown"))'
	mut code, mut out := run_quiet([python, '-I', '-c', import_code])
	mut isolated := true
	if code != 0 {
		code, out = run_quiet([python, '-c', import_code])
		isolated = false
	}
	mut entry := map[string]json2.Any{}
	if code == 0 {
		lines := out.split_into_lines()
		ver := if lines.len > 0 { lines[lines.len - 1] } else { 'unknown' }
		entry['available'] = json2.Any(true)
		entry['version'] = json2.Any(ver)
		if !isolated {
			entry['isolation'] = json2.Any('user-site fallback (not importable under python -I)')
		}
		return entry
	}
	entry['available'] = json2.Any(false)
	entry['reason'] = json2.Any("python module '${name}' is not importable")
	return entry
}

// detect_capabilities checks Python libraries, CBLAS, LAPACKE, and CUDA devices.
pub fn detect_capabilities(python string) map[string]map[string]json2.Any {
	mut caps := map[string]map[string]json2.Any{}
	caps['numpy'] = probe_python_module(python, 'numpy')
	caps['torch'] = probe_python_module(python, 'torch')
	caps['scipy'] = probe_python_module(python, 'scipy')

	pkg := os.find_abs_path_of_executable('pkg-config') or { '' }
	ld_out := if _ := os.find_abs_path_of_executable('ldconfig') {
		_, ldo := run_quiet(['ldconfig', '-p'])
		ldo
	} else {
		''
	}
	ob_code := if pkg != '' {
		c, _ := run_quiet([pkg, '--exists', 'openblas'])
		c
	} else {
		1
	}
	openblas := ob_code == 0 || ld_out.contains('libopenblas.so')
	if openblas {
		caps['cblas'] = {
			'available': json2.Any(true)
			'library':   json2.Any('openblas')
		}
	} else {
		caps['cblas'] = {
			'available': json2.Any(false)
			'reason':    json2.Any('libopenblas (linked by -d vsl_blas_cblas) not found')
		}
	}
	lap_code := if pkg != '' {
		c, _ := run_quiet([pkg, '--exists', 'lapacke'])
		c
	} else {
		1
	}
	lapacke := lap_code == 0 || os.exists('/usr/include/lapacke.h')
	if lapacke {
		caps['lapacke'] = {
			'available': json2.Any(true)
		}
	} else {
		caps['lapacke'] = {
			'available': json2.Any(false)
			'reason':    json2.Any('lapacke headers/pkg-config entry not found')
		}
	}
	if nvidia := os.find_abs_path_of_executable('nvidia-smi') {
		nv_code, nv_out := run_quiet([nvidia, '-L'])
		if nv_code == 0 {
			caps['cuda_device'] = {
				'available': json2.Any(true)
				'devices':   json2.Any(nv_out)
			}
			return caps
		}
	}
	caps['cuda_device'] = {
		'available': json2.Any(false)
		'reason':    json2.Any('nvidia-smi reports no CUDA device')
	}
	return caps
}

pub struct RunResult {
pub mut:
	spec    RunSpec
	status  string // 'ok' | 'skipped' | 'failed'
	reason  string
	outputs []string
}

pub struct MatrixRunner {
pub mut:
	here           string
	v_command      []string
	build_dir      string
	cc             string
	python         string
	threads        int
	reps           int
	warmup_runs    int
	run_timeout    int
	reuse_binaries bool
	caps           map[string]map[string]json2.Any
	results        map[string]RunResult
}

fn (r &MatrixRunner) child_env() map[string]string {
	mut env := os.environ()
	if 'VJOBS' !in env {
		env['VJOBS'] = '${r.threads}'
	}
	env['OPENBLAS_NUM_THREADS'] = '${r.threads}'
	env['OMP_NUM_THREADS'] = '${r.threads}'
	if 'MKL_NUM_THREADS' !in env {
		env['MKL_NUM_THREADS'] = '${r.threads}'
	}
	return env
}

fn (r &MatrixRunner) missing(spec RunSpec) ?string {
	for req in spec.requires {
		if info := r.caps[req] {
			avail := info['available'] or { json2.Any(false) }
			if !(avail is bool && avail) {
				reason := (info['reason'] or { json2.Any('not available') }).str()
				return '${req}: ${reason}'
			}
		} else {
			return '${req}: not available'
		}
	}
	return none
}

fn run_capture(command []string, env map[string]string) (int, string, string) {
	if command.len == 0 {
		return 1, '', 'empty command'
	}
	exe := os.find_abs_path_of_executable(command[0]) or { command[0] }
	mut p := os.new_process(exe)
	if command.len > 1 {
		p.set_args(command[1..])
	}
	p.set_environment(env)
	p.set_redirect_stdio()
	p.run()
	out := p.stdout_slurp()
	err_out := p.stderr_slurp()
	p.wait()
	code := p.code
	p.close()
	return code, out, err_out
}

fn compile_error_msg(stderr_text string) string {
	lines := stderr_text.split_into_lines().map(it.trim_space())
	for idx, l in lines {
		if l == 'builder error:' {
			mut tail := []string{}
			for j := idx + 1; j < lines.len && tail.len < 2; j++ {
				if lines[j] != '' && !lines[j].starts_with('=') {
					tail << lines[j]
				}
			}
			if tail.len > 0 {
				return tail.join(' ')
			}
		}
	}
	mut errs := []string{}
	for l in lines {
		if l.contains('error:') {
			errs << l
			if errs.len >= 3 {
				break
			}
		}
	}
	if errs.len > 0 {
		return errs.join(' / ')
	}
	return 'unknown compiler failure'
}

fn (mut r MatrixRunner) prepare(spec RunSpec) ![]string {
	source := os.join_path(r.here, spec.source)
	if spec.kind == 'py' {
		mut cmd := [r.python, source]
		cmd << spec.args
		return cmd
	}
	suffix := $if windows { '.exe' } $else { '' }
	binary := os.join_path(r.build_dir, spec.key + suffix)
	if r.reuse_binaries && os.exists(binary) {
		return [binary]
	}
	os.mkdir_all(r.build_dir) or {}
	mut cmd := r.v_command.clone()
	cmd << ['-no-parallel', '-cc', r.cc, '-prod']
	cmd << spec.flags
	cmd << ['-o', binary, source]
	eprintln('[build] ${spec.key}: ${cmd.join(' ')}')
	code, _, err_out := run_capture(cmd, r.child_env())
	if code != 0 || !os.exists(binary) {
		return error('V compile failed (${code}): ${compile_error_msg(err_out)}')
	}
	return [binary]
}

// execute runs (or returns cached) execution results for spec.
pub fn (mut r MatrixRunner) execute(spec RunSpec) RunResult {
	if spec.key in r.results {
		return r.results[spec.key]
	}
	if reason := r.missing(spec) {
		res := RunResult{
			spec:   spec
			status: 'skipped'
			reason: reason
		}
		r.results[spec.key] = res
		return res
	}
	command := r.prepare(spec) or {
		res := RunResult{
			spec:   spec
			status: 'failed'
			reason: err.msg()
		}
		r.results[spec.key] = res
		return res
	}
	mut outputs := []string{}
	total := r.warmup_runs + r.reps
	for idx := 0; idx < total; idx++ {
		code, out_s, err_s := run_capture(command, r.child_env())
		if code != 0 {
			combined := if err_s.trim_space() != '' {
				err_s.trim_space()
			} else {
				out_s.trim_space()
			}
			lines := combined.split_into_lines()
			tail := if lines.len > 3 { lines[lines.len - 3..] } else { lines }
			res := RunResult{
				spec:   spec
				status: 'failed'
				reason: 'exit ${code}: ${tail.join(' / ')}'
			}
			r.results[spec.key] = res
			return res
		}
		if idx >= r.warmup_runs {
			outputs << out_s
		}
	}
	res := RunResult{
		spec:    spec
		status:  'ok'
		outputs: outputs
	}
	r.results[spec.key] = res
	return res
}

// --------------------------------------------------------------------------
// Aggregation & pairing
// --------------------------------------------------------------------------

pub struct AggEntry {
pub mut:
	first     Case
	ms        []f64
	checksums []f64
}

pub struct RunStats {
pub:
	median_ms  f64
	min_ms     f64
	max_ms     f64
	rel_spread f64
	reps       int
}

// aggregate merges per-execution case lists into ordered per-case timing lists.
pub fn aggregate(per_run [][]Case) ![]AggEntry {
	mut merged := map[string]AggEntry{}
	mut order := []string{}
	for cases in per_run {
		mut seen := map[string]bool{}
		for c in cases {
			k := c.key()
			if k in seen {
				return error('duplicate case ${k} within one run')
			}
			seen[k] = true
			if k !in merged {
				merged[k] = AggEntry{
					first: c
				}
				order << k
			}
			if !is_finite(c.ms) || c.ms <= 0.0 {
				return error('non-positive or non-finite time for ${k}: ${c.ms}')
			}
			merged[k].ms << c.ms
			if c.has_checksum {
				merged[k].checksums << c.checksum
			}
		}
	}
	reps := per_run.len
	mut out := []AggEntry{cap: order.len}
	for k in order {
		if merged[k].ms.len != reps {
			return error('case ${k} missing from some executions')
		}
		out << merged[k]
	}
	return out
}

// stats_of computes median, min, max, relative spread, and sample count.
pub fn stats_of(values []f64) RunStats {
	mut sorted := values.clone()
	sorted.sort()
	mid := sorted.len / 2
	median := if sorted.len % 2 == 1 {
		sorted[mid]
	} else {
		(sorted[mid - 1] + sorted[mid]) / 2.0
	}
	min_v := sorted[0]
	max_v := sorted[sorted.len - 1]
	spread := if median > 0.0 { (max_v - min_v) / median } else { 0.0 }
	return RunStats{
		median_ms:  median
		min_ms:     min_v
		max_ms:     max_v
		rel_spread: spread
		reps:       values.len
	}
}

fn make_skip_entry(bench string, backend string, side string, status string, reason string, prov map[string]json2.Any) map[string]json2.Any {
	mut m := map[string]json2.Any{}
	m['benchmark'] = json2.Any(bench)
	m['backend'] = json2.Any(backend)
	m['side'] = json2.Any(side)
	m['status'] = json2.Any(status)
	m['reason'] = json2.Any(reason)
	if prov.len > 0 {
		m['provenance'] = json2.Any(prov)
	}
	return m
}

// build_group executes/reads one Group and returns (optional benchmark JSON map, skipped records).
pub fn build_group(group Group, mut runner MatrixRunner) (?map[string]json2.Any, []map[string]json2.Any) {
	mut skipped := []map[string]json2.Any{}
	vtl_spec := find_run_spec(group.vtl_run) or { return none, skipped }
	base_spec := find_run_spec(group.base_run) or { return none, skipped }
	vtl_run := runner.execute(vtl_spec)
	base_run := runner.execute(base_spec)
	base := group.baseline

	if vtl_run.status != 'ok' {
		st := if vtl_run.status == 'skipped' { 'skipped' } else { 'failed' }
		skipped << make_skip_entry(group.benchmark, group.backend, 'vtl', st, vtl_run.reason,
			map[string]json2.Any{})
		return none, skipped
	}

	mut vtl_per_run := [][]Case{cap: vtl_run.outputs.len}
	for text in vtl_run.outputs {
		parsed := dispatch_parser(group.vtl_parser, text) or {
			skipped << make_skip_entry(group.benchmark, group.backend, 'vtl', 'failed',
				'cannot parse VTL output: ${err}', map[string]json2.Any{})
			return none, skipped
		}
		vtl_per_run << parsed
	}
	vtl_entries := aggregate(vtl_per_run) or {
		skipped << make_skip_entry(group.benchmark, group.backend, 'vtl', 'failed',
			'cannot parse VTL output: ${err}', map[string]json2.Any{})
		return none, skipped
	}
	if vtl_entries.len == 0 {
		skipped << make_skip_entry(group.benchmark, group.backend, 'vtl', 'failed',
			'VTL output contained no parseable cases', map[string]json2.Any{})
		return none, skipped
	}

	mut base_by_key := map[string]AggEntry{}
	mut base_status := 'ok'
	if base_run.status != 'ok' {
		base_status = base_run.status
		mut prov := map[string]json2.Any{}
		for req in base_run.spec.requires {
			if cap := runner.caps[req] {
				prov[req] = json2.Any(cap)
			} else {
				prov[req] = json2.null
			}
		}
		skipped << make_skip_entry(group.benchmark, group.backend, base, base_status,
			base_run.reason, prov)
	} else {
		mut base_per_run := [][]Case{cap: base_run.outputs.len}
		mut parse_err := ''
		for text in base_run.outputs {
			parsed := dispatch_parser(group.base_parser, text) or {
				parse_err = err.msg()
				break
			}
			base_per_run << parsed
		}
		if parse_err != '' {
			base_status = 'failed'
			skipped << make_skip_entry(group.benchmark, group.backend, base, 'failed',
				'cannot parse ${base} output: ${parse_err}', map[string]json2.Any{})
		} else {
			base_entries := aggregate(base_per_run) or {
				base_status = 'failed'
				skipped << make_skip_entry(group.benchmark, group.backend, base, 'failed',
					'cannot parse ${base} output: ${err}', map[string]json2.Any{})
				[]AggEntry{}
			}
			for be in base_entries {
				base_by_key[be.first.key()] = be
			}
		}
	}

	mut results := []json2.Any{cap: vtl_entries.len}
	for entry in vtl_entries {
		c := entry.first
		vtl_stats := stats_of(entry.ms)
		mut shape_any := []json2.Any{cap: c.shape.len}
		for s in c.shape {
			shape_any << json2.Any(s)
		}
		mut rec := map[string]json2.Any{}
		rec['operation'] = json2.Any(c.operation)
		rec['dtype'] = json2.Any(c.dtype)
		rec['shape'] = json2.Any(shape_any)
		rec['case'] = json2.Any(case_name(c))
		rec['backend'] = json2.Any(group.backend)
		rec['vtl_median_ms'] = json2.Any(vtl_stats.median_ms)
		rec['vtl_min_ms'] = json2.Any(vtl_stats.min_ms)
		rec['vtl_max_ms'] = json2.Any(vtl_stats.max_ms)
		rec['vtl_rel_spread'] = json2.Any(vtl_stats.rel_spread)
		rec['reps'] = json2.Any(vtl_stats.reps)
		if c.has_stddev {
			rec['vtl_inner_stddev_ms'] = json2.Any(c.stddev_ms)
		}
		has_vtl_chk := entry.checksums.len > 0
		vtl_chk := if has_vtl_chk { entry.checksums[0] } else { 0.0 }
		rec['vtl_checksum'] = if has_vtl_chk { json2.Any(vtl_chk) } else { json2.null }

		key := c.key()
		if base_status != 'ok' {
			rec['baseline_status'] = json2.Any(base_status)
			rec['correctness_status'] = json2.Any('not_compared')
		} else if key !in base_by_key {
			rec['baseline_status'] = json2.Any('no_matching_case')
			rec['correctness_status'] = json2.Any('not_compared')
		} else {
			base_entry := base_by_key[key]
			base_stats := stats_of(base_entry.ms)
			rec['${base}_median_ms'] = json2.Any(base_stats.median_ms)
			rec['${base}_min_ms'] = json2.Any(base_stats.min_ms)
			rec['${base}_max_ms'] = json2.Any(base_stats.max_ms)
			rec['${base}_rel_spread'] = json2.Any(base_stats.rel_spread)
			rec['${base}_over_vtl'] = json2.Any(base_stats.median_ms / vtl_stats.median_ms)
			has_base_chk := base_entry.checksums.len > 0
			base_chk := if has_base_chk { base_entry.checksums[0] } else { 0.0 }
			rec['${base}_checksum'] = if has_base_chk { json2.Any(base_chk) } else { json2.null }
			rec['baseline_status'] = json2.Any('ok')
			if group.has_statistical && has_vtl_chk && has_base_chk {
				ok_stat := math.abs(vtl_chk - group.stat_expected) <= group.stat_tolerance
					&& math.abs(base_chk - group.stat_expected) <= group.stat_tolerance
				rec['checksum_validation'] = json2.Any('statistical')
				rec['correctness_status'] = json2.Any(if ok_stat { 'pass' } else { 'fail' })
			} else if !has_vtl_chk || !has_base_chk {
				rec['correctness_status'] = json2.Any('unchecked')
			} else {
				err_val := math.abs(vtl_chk - base_chk)
				rec['checksum_abs_error'] = json2.Any(err_val)
				rec['checksum_validation'] = json2.Any('rtol=${group.rtol:g}')
				ok_chk := err_val <= group.rtol * math.max(1.0, math.abs(base_chk))
				rec['correctness_status'] = json2.Any(if ok_chk { 'pass' } else { 'fail' })
			}
		}
		results << json2.Any(rec)
	}

	mut bench := map[string]json2.Any{}
	bench['benchmark'] = json2.Any(group.benchmark)
	bench['backend'] = json2.Any(group.backend)
	bench['baseline'] = json2.Any(base)
	bench['unit'] = json2.Any('ms')
	bench['ratio_definition'] = json2.Any('${base}_over_vtl = ${base} median time / VTL median time (measured, host-specific)')
	bench['note'] = json2.Any(group.note)
	bench['status'] = json2.Any(if base_status == 'ok' { 'ok' } else { 'partial' })
	bench['results'] = json2.Any(results)
	return bench, skipped
}

fn fmt_ms_cell(record map[string]json2.Any, prefix_str string) string {
	med_any := record['${prefix_str}_median_ms'] or { return '-' }
	if med_any is json2.Null {
		return '-'
	}
	med := med_any.f64()
	min_v := (record['${prefix_str}_min_ms'] or { json2.Any(0.0) }).f64()
	max_v := (record['${prefix_str}_max_ms'] or { json2.Any(0.0) }).f64()
	return '${med:.4g} (${min_v:.3g}-${max_v:.3g})'
}

fn mstr(m map[string]json2.Any, key string) string {
	val := m[key] or { return '' }
	if val is json2.Null {
		return ''
	}
	return val.str()
}

// markdown renders a matrix payload into a Markdown report.
pub fn markdown(payload map[string]json2.Any) string {
	env := (payload['environment'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	method := (payload['method'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	torch_str := mstr(env, 'torch_version')
	torch_disp := if torch_str != '' { torch_str } else { 'not installed' }

	mut lines := [
		'# VTL benchmark matrix',
		'',
		'- schema_version: ${payload['schema_version'] or { json2.Any(matrix_schema_version) }}; generated: ${mstr(payload, 'generated_utc')}',
		'- host: ${mstr(env, 'os')} (${mstr(env, 'machine')}), logical CPUs ${env['logical_cpu_count'] or { json2.Any(0) }}',
		'- V: ${mstr(env, 'v_version')}; C compiler: ${mstr(env, 'c_compiler')}; NumPy: ${mstr(env, 'numpy_version')}; PyTorch: ${torch_disp}',
		'- method: `-prod` build, ${method['warmup_runs'] or { json2.Any(0) }} discarded + ${method['reps'] or { json2.Any(1) }} recorded executions per driver, threads=${method['threads'] or { json2.Any(2) }}',
		'- cells show `median (min-max)` milliseconds across executions; `ratio` is baseline time / VTL time as measured (>1: the VTL run took less time on this host).',
		'',
		'| benchmark | backend | case | dtype | VTL ms | baseline | baseline ms | ratio | check |',
		'| --- | --- | --- | --- | ---: | --- | ---: | ---: | --- |',
	]
	benches := (payload['benchmarks'] or { json2.Any([]json2.Any{}) }).as_array()
	for b_any in benches {
		bench := b_any.as_map()
		base := mstr(bench, 'baseline')
		results := (bench['results'] or { json2.Any([]json2.Any{}) }).as_array()
		for r_any in results {
			rec := r_any.as_map()
			ratio_any := rec['${base}_over_vtl'] or { json2.null }
			ratio_str := if ratio_any is json2.Null { '-' } else { '${ratio_any.f64():.2f}' }
			lines << '| ${mstr(bench, 'benchmark')} | ${mstr(bench, 'backend')} | ${mstr(rec, 'case')} | ${mstr(rec, 'dtype')} | ${fmt_ms_cell(rec, 'vtl')} | ${base} | ${fmt_ms_cell(rec, base)} | ${ratio_str} | ${mstr(rec, 'correctness_status')} |'
		}
	}
	lines << ''
	lines << '## Skipped / failed records'
	lines << ''
	skips := (payload['skipped'] or { json2.Any([]json2.Any{}) }).as_array()
	if skips.len > 0 {
		lines << '| benchmark | backend | side | status | reason |'
		lines << '| --- | --- | --- | --- | --- |'
		for s_any in skips {
			item := s_any.as_map()
			reason := mstr(item, 'reason').replace('|', '/').replace('\n', ' ')
			lines << '| ${mstr(item, 'benchmark')} | ${mstr(item, 'backend')} | ${mstr(item, 'side')} | ${mstr(item, 'status')} | ${reason} |'
		}
	} else {
		lines << 'None.'
	}
	lines << ''
	return lines.join('\n')
}

// capture_environment builds the full environment metadata map for matrix JSON output.
pub fn capture_environment(caps map[string]map[string]json2.Any, v_command []string, cc string, threads int) map[string]json2.Any {
	mut env := environment_metadata()
	mut v_ver_cmd := v_command.clone()
	v_ver_cmd << 'version'
	v_code, v_out := run_quiet(v_ver_cmd)
	if (env['v_version'] or { json2.null }) is json2.Null && v_code == 0 && v_out != '' {
		env['v_version'] = json2.Any(v_out.split_into_lines()[0] or { v_out })
	}
	cc_code, cc_out := run_quiet([cc, '--version'])
	if (env['c_compiler'] or { json2.null }) is json2.Null && cc_code == 0 && cc_out != '' {
		env['c_compiler'] = json2.Any(cc_out.split_into_lines()[0] or { cc_out })
	}
	if (env['numpy_version'] or { json2.null }) is json2.Null {
		if np_cap := caps['numpy'] {
			env['numpy_version'] = np_cap['version'] or { json2.null }
		}
	}
	if t_cap := caps['torch'] {
		env['torch_version'] = t_cap['version'] or { json2.null }
	} else {
		env['torch_version'] = json2.null
	}
	if s_cap := caps['scipy'] {
		env['scipy_version'] = s_cap['version'] or { json2.null }
	} else {
		env['scipy_version'] = json2.null
	}
	env['threads'] = json2.Any(threads)
	mut caps_any := map[string]json2.Any{}
	for k, v in caps {
		caps_any[k] = json2.Any(v)
	}
	env['capabilities'] = json2.Any(caps_any)
	return env
}
