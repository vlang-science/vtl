module vtl

import math
import simd

// normalize_logsumexp_axes validates and sorts axes (supporting negative
// indices), rejecting duplicates. An empty axes list selects every axis 0..rank-1.
fn normalize_logsumexp_axes(axes []int, rank int, op string) ![]int {
	if axes.len == 0 {
		mut all := []int{len: rank}
		for i in 0 .. rank {
			all[i] = i
		}
		return all
	}
	if rank == 0 {
		return error('${op}: cannot reduce explicit axes on a 0-D scalar tensor')
	}
	mut seen := []bool{len: rank}
	mut out := []int{cap: axes.len}
	for axis in axes {
		na := if axis < 0 { axis + rank } else { axis }
		if na < 0 || na >= rank {
			return error('${op}: axis ${axis} out of bounds for rank ${rank}')
		}
		if seen[na] {
			return error('${op}: duplicate axis ${axis}')
		}
		seen[na] = true
		out << na
	}
	out.sort()
	return out
}

@[inline]
fn lse_neumaier_add(sum f64, comp f64, term f64) (f64, f64) {
	t := sum + term
	if math.abs(sum) >= math.abs(term) {
		return t, comp + ((sum - t) + term)
	}
	return t, comp + ((term - t) + sum)
}

// reduce_slice_logsumexp computes log(sum(exp(vals))) stably for a slice of
// finite/infinite/NaN f64 values. Empty returns -inf; NaN takes precedence
// over +inf regardless of order; +inf returns +inf; all -inf returns -inf.
fn reduce_slice_logsumexp(vals []f64) f64 {
	if vals.len == 0 {
		return math.inf(-1)
	}
	mut maximum := math.inf(-1)
	for v in vals {
		if math.is_nan(v) {
			return math.nan()
		}
		if v > maximum {
			maximum = v
		}
	}
	if math.is_inf(maximum, 0) {
		return maximum
	}
	mut skipped := false
	mut sum := 0.0
	mut comp := 0.0
	for v in vals {
		if !skipped && v == maximum {
			skipped = true
			continue
		}
		sum, comp = lse_neumaier_add(sum, comp, math.exp(v - maximum))
	}
	return maximum + math.log1p(sum + comp)
}

// checked_shape_size validates non-negative dimensions and returns the exact
// int element count, returning an error if the product overflows int.
fn checked_shape_size(shape []int, op string) !int {
	mut has_zero := false
	for d in shape {
		if d < 0 {
			return error('${op}: negative dimension ${d}')
		}
		if d == 0 {
			has_zero = true
		}
	}
	if has_zero {
		return 0
	}
	mut total := 1
	for d in shape {
		if d > 1 && total > max_int / d {
			return error('${op}: shape ${shape} overflows int size')
		}
		total *= d
	}
	return total
}

struct LogSumExpPlan {
	out_shape []int
	red_dims  []int
	kept_axes []int
	kept_dims []int
	red_size  int
	out_size  int
}

// prepare_logsumexp_plan computes output and reduction dimensions and checks
// both sizes for int overflow before allocating any output storage.
fn prepare_logsumexp_plan(shape []int, norm_axes []int, keepdims bool, op string) !LogSumExpPlan {
	rank := shape.len
	mut is_reduced := []bool{len: rank}
	mut out_shape := []int{cap: rank}
	mut red_dims := []int{cap: norm_axes.len}
	mut kept_axes := []int{cap: rank}
	mut kept_dims := []int{cap: rank}
	for ax in norm_axes {
		is_reduced[ax] = true
		red_dims << shape[ax]
	}
	for ax in 0 .. rank {
		if is_reduced[ax] {
			if keepdims {
				out_shape << 1
			}
		} else {
			out_shape << shape[ax]
			kept_axes << ax
			kept_dims << shape[ax]
		}
	}
	out_size := checked_shape_size(out_shape, op)!
	red_size := if out_size == 0 { 0 } else { checked_shape_size(red_dims, op)! }
	return LogSumExpPlan{
		out_shape: out_shape
		red_dims:  red_dims
		kept_axes: kept_axes
		kept_dims: kept_dims
		red_size:  red_size
		out_size:  out_size
	}
}

// logsumexp reduces a floating-point tensor along the specified axes using a
// stable shifted log1p formulation with Neumaier compensation.
//
// Contract:
// - Supports f32 and f64 (working in f64 precision before casting back to T);
//   other dtypes return an error.
// - Empty `axes` reduces all axes (unlike `min_axes`, which returns a copy).
//   Negative axes are supported; invalid or duplicate axes return an error.
// - Empty reduced axes produce -inf at every output position; oversized output
//   shapes that overflow `int` return an error before allocation.
// - NaN takes precedence over +inf regardless of order; all -inf returns -inf.
// - Preserves input storage unmodified and supports noncontiguous, sliced,
//   transposed, and broadcasted views.
pub fn (t &Tensor[T]) logsumexp[T](axes []int, keepdims bool) !&Tensor[T] {
	$if T is f32 || T is f64 {
		rank := t.rank()
		norm_axes := normalize_logsumexp_axes(axes, rank, 'logsumexp')!
		if rank == 0 {
			val := t.get_nth(0)
			return from_array[T]([val], []int{}, memory: .row_major)
		}
		plan := prepare_logsumexp_plan(t.shape, norm_axes, keepdims, 'logsumexp')!
		mut result := empty[T](plan.out_shape, memory: .row_major)
		if plan.out_size == 0 {
			return result
		}
		if plan.red_size == 0 {
			for i in 0 .. result.size {
				result.data.data[i] = T(math.inf(-1))
			}
			return result
		}
		// Fast path: contiguous last-axis reduction without multi-index allocation.
		if norm_axes.len == 1 && norm_axes[0] == rank - 1 && is_dense_linear(t) {
			n := t.shape[rank - 1]
			mut buf := []f64{len: n}
			for r in 0 .. result.size {
				base := r * n
				for c in 0 .. n {
					buf[c] = f64(t.data.data[base + c])
				}
				result.data.data[r] = T(reduce_slice_logsumexp(buf))
			}
			return result
		}
		// General strided path covering arbitrary axis sets, transposes, slices, broadcasts.
		mut in_idx := []int{len: rank}
		mut buf := []f64{len: plan.red_size}
		for out_lin in 0 .. result.size {
			// Decode kept coordinates into in_idx
			mut rem := out_lin
			for i := plan.kept_axes.len - 1; i >= 0; i-- {
				d := plan.kept_dims[i]
				in_idx[plan.kept_axes[i]] = rem % d
				rem /= d
			}
			// Enumerate reduced coordinates
			for r_lin in 0 .. plan.red_size {
				mut rrem := r_lin
				for i := norm_axes.len - 1; i >= 0; i-- {
					d := plan.red_dims[i]
					in_idx[norm_axes[i]] = rrem % d
					rrem /= d
				}
				buf[r_lin] = f64(t.get(in_idx))
			}
			result.data.data[out_lin] = T(reduce_slice_logsumexp(buf))
		}
		return result
	} $else {
		return error('logsumexp requires f32 or f64 tensors')
	}
}

// logsumexp_masked computes axis-aware logsumexp while omitting entries where
// mask is true (matching VTL's MaskedArray convention). The mask broadcasts to
// t.shape. An all-masked slice returns -inf.
pub fn (t &Tensor[T]) logsumexp_masked[T](mask &Tensor[bool], axes []int, keepdims bool) !&Tensor[T] {
	$if T is f32 || T is f64 {
		bmask := mask.broadcast_to(t.shape) or {
			return error('logsumexp_masked: mask shape ${mask.shape} cannot broadcast to ${t.shape}')
		}
		rank := t.rank()
		norm_axes := normalize_logsumexp_axes(axes, rank, 'logsumexp_masked')!
		if rank == 0 {
			val := if bmask.get_nth(0) { T(math.inf(-1)) } else { t.get_nth(0) }
			return from_array[T]([val], []int{}, memory: .row_major)
		}
		plan := prepare_logsumexp_plan(t.shape, norm_axes, keepdims, 'logsumexp_masked')!
		mut result := empty[T](plan.out_shape, memory: .row_major)
		if plan.out_size == 0 {
			return result
		}
		if plan.red_size == 0 {
			for i in 0 .. result.size {
				result.data.data[i] = T(math.inf(-1))
			}
			return result
		}
		mut in_idx := []int{len: rank}
		mut vals := []f64{cap: plan.red_size}
		for out_lin in 0 .. result.size {
			mut rem := out_lin
			for i := plan.kept_axes.len - 1; i >= 0; i-- {
				d := plan.kept_dims[i]
				in_idx[plan.kept_axes[i]] = rem % d
				rem /= d
			}
			vals.clear()
			for r_lin in 0 .. plan.red_size {
				mut rrem := r_lin
				for i := norm_axes.len - 1; i >= 0; i-- {
					d := plan.red_dims[i]
					in_idx[norm_axes[i]] = rrem % d
					rrem /= d
				}
				if !bmask.get(in_idx) {
					vals << f64(t.get(in_idx))
				}
			}
			result.data.data[out_lin] = T(reduce_slice_logsumexp(vals))
		}
		return result
	} $else {
		return error('logsumexp_masked requires f32 or f64 tensors')
	}
}

// log_softmax_slice computes stable log-softmax along one slice into out.
// Preserves shift invariance, small tails, NaN precedence, first-+inf tie
// convention (0 at first +inf, -inf elsewhere), and all--inf -> all NaN.
fn log_softmax_slice(vals []f64, mut out []f64) {
	n := vals.len
	mut maximum := math.inf(-1)
	for v in vals {
		if math.is_nan(v) {
			for i in 0 .. n {
				out[i] = math.nan()
			}
			return
		}
		if v > maximum {
			maximum = v
		}
	}
	if math.is_inf(maximum, 1) {
		mut found := false
		for i, v in vals {
			if !found && math.is_inf(v, 1) {
				out[i] = 0.0
				found = true
			} else {
				out[i] = math.inf(-1)
			}
		}
		return
	}
	if math.is_inf(maximum, -1) {
		for i in 0 .. n {
			out[i] = math.nan()
		}
		return
	}
	mut skipped := false
	mut sum := 0.0
	mut comp := 0.0
	for v in vals {
		if !skipped && v == maximum {
			skipped = true
			continue
		}
		sum, comp = lse_neumaier_add(sum, comp, math.exp(v - maximum))
	}
	shifted_lse := math.log1p(sum + comp)
	for i, v in vals {
		out[i] = (v - maximum) - shifted_lse
	}
}

@[inline]
fn lse_f32x8_bits_to_i32x8(v simd.F32x8) simd.I32x8 {
	mut r := simd.I32x8{}
	$if @BACKEND == 'c' {
		unsafe {
			C.memcpy(&r, &v, int(sizeof(simd.I32x8)))
		}
	} $else {
		arr := v.to_array()
		mut out := [8]i32{}
		for i in 0 .. 8 {
			out[i] = i32(math.f32_bits(arr[i]))
		}
		r = simd.from_array_i32x8(out)
	}
	return r
}

@[inline]
fn lse_i32x8_bits_to_f32x8(v simd.I32x8) simd.F32x8 {
	mut r := simd.F32x8{}
	$if @BACKEND == 'c' {
		unsafe {
			C.memcpy(&r, &v, int(sizeof(simd.F32x8)))
		}
	} $else {
		arr := v.to_array()
		mut out := [8]f32{}
		for i in 0 .. 8 {
			out[i] = math.f32_from_bits(u32(arr[i]))
		}
		r = simd.from_array_f32x8(out)
	}
	return r
}

@[inline]
fn lse_simd_exp_nonpos_f32x8(x simd.F32x8) simd.F32x8 {
	min_x := simd.splat_f32x8(f32(-88.02969193))
	inv_ln2 := simd.splat_f32x8(f32(1.44269504088896341))
	magic := simd.splat_f32x8(f32(12582912.0))
	neg_ln2_hi := simd.splat_f32x8(f32(-0.693145751953125))
	neg_ln2_lo := simd.splat_f32x8(f32(-1.428606765330187045e-6))
	c1 := simd.splat_f32x8(f32(1.0))
	c2 := simd.splat_f32x8(f32(0.4999999403953552))
	c3 := simd.splat_f32x8(f32(0.1666652113199234))
	c4 := simd.splat_f32x8(f32(0.04166838526725769))
	c5 := simd.splat_f32x8(f32(0.008368674665689468))
	c6 := simd.splat_f32x8(f32(0.001381447771564126))
	bias := simd.splat_i32x8(i32(127))

	xc := simd.select_f32x8(x.lt(min_x), min_x, x)
	t := xc * inv_ln2 + magic
	kf := t - magic
	r := (xc + kf * neg_ln2_hi) + kf * neg_ln2_lo
	r2 := r * r
	p01 := c1 + r
	p23 := c2 + c3 * r
	p45 := c4 + c5 * r
	p456 := p45 + c6 * r2
	poly := p01 + r2 * (p23 + r2 * p456)
	pow2k := lse_i32x8_bits_to_f32x8((lse_f32x8_bits_to_i32x8(t) + bias).shl(23))
	return poly * pow2k
}

@[direct_array_access; inline]
fn lse_load_f32x8(src []f32, offset int) simd.F32x8 {
	$if @BACKEND == 'c' {
		mut r := simd.F32x8{}
		unsafe {
			C.memcpy(&r, &f32(src.data) + offset, 32)
		}
		return r
	} $else {
		return simd.load_f32x8_at(src, offset)
	}
}

@[direct_array_access; inline]
fn lse_store_f32x8(mut dst []f32, offset int, v simd.F32x8) {
	$if @BACKEND == 'c' {
		unsafe {
			C.memcpy(&f32(dst.data) + offset, &v, 32)
		}
	} $else {
		v.store_at(mut dst, offset)
	}
}

@[direct_array_access]
fn log_softmax_last_axis_f32_simd(in_f32 []f32, rows int, n int, mut out_f32 []f32) {
	if rows <= 0 || n < 8 || in_f32.len < rows * n || out_f32.len < rows * n {
		return
	}
	mut in_buf := []f64{}
	mut out_buf := []f64{}
	for r in 0 .. rows {
		base := r * n
		mut m0 := lse_load_f32x8(in_f32, base)
		mut c := 8
		if n >= 16 {
			mut m1 := lse_load_f32x8(in_f32, base + 8)
			c = 16
			for ; c + 16 <= n; c += 16 {
				v0 := lse_load_f32x8(in_f32, base + c)
				v1 := lse_load_f32x8(in_f32, base + c + 8)
				m0 = simd.select_f32x8(m0.lt(v0), v0, m0)
				m1 = simd.select_f32x8(m1.lt(v1), v1, m1)
			}
			m0 = simd.select_f32x8(m0.lt(m1), m1, m0)
		}
		for ; c + 8 <= n; c += 8 {
			v0 := lse_load_f32x8(in_f32, base + c)
			m0 = simd.select_f32x8(m0.lt(v0), v0, m0)
		}
		m_arr := m0.to_array()
		mut max_val := m_arr[0]
		for lane in 1 .. 8 {
			if m_arr[lane] > max_val {
				max_val = m_arr[lane]
			}
		}
		for ; c < n; c++ {
			v := in_f32[base + c]
			if v > max_val {
				max_val = v
			}
		}
		mut use_fallback := !math.is_finite(f64(max_val))
		mut exp_sum := f32(0.0)
		if !use_fallback {
			vmax := simd.splat_f32x8(max_val)
			mut sum0 := simd.splat_f32x8(0.0)
			mut sum1 := simd.splat_f32x8(0.0)
			mut i := 0
			for ; i + 16 <= n; i += 16 {
				sum0 = sum0 + lse_simd_exp_nonpos_f32x8(lse_load_f32x8(in_f32, base + i) - vmax)
				sum1 = sum1 + lse_simd_exp_nonpos_f32x8(lse_load_f32x8(in_f32, base + i + 8) - vmax)
			}
			for ; i + 8 <= n; i += 8 {
				sum0 = sum0 + lse_simd_exp_nonpos_f32x8(lse_load_f32x8(in_f32, base + i) - vmax)
			}
			s_arr := (sum0 + sum1).to_array()
			exp_sum = ((s_arr[0] + s_arr[1]) + (s_arr[2] + s_arr[3])) +
				((s_arr[4] + s_arr[5]) + (s_arr[6] + s_arr[7]))
			for ; i < n; i++ {
				exp_sum += f32(math.exp(f64(in_f32[base + i] - max_val)))
			}
			if !(exp_sum > f32(1.0001)) || !math.is_finite(f64(exp_sum)) {
				// Preserve exact NaN/Inf and tiny-tail log1p precision via f64 fallback.
				use_fallback = true
			}
		}
		if use_fallback {
			if in_buf.len != n {
				in_buf = []f64{len: n}
				out_buf = []f64{len: n}
			}
			for k in 0 .. n {
				in_buf[k] = f64(in_f32[base + k])
			}
			log_softmax_slice(in_buf, mut out_buf)
			for k in 0 .. n {
				out_f32[base + k] = f32(out_buf[k])
			}
			continue
		}
		log_sum := f32(math.log(f64(exp_sum)))
		vmax := simd.splat_f32x8(max_val)
		vlog := simd.splat_f32x8(log_sum)
		mut j := 0
		for ; j + 16 <= n; j += 16 {
			lse_store_f32x8(mut out_f32, base + j, (lse_load_f32x8(in_f32, base + j) - vmax) - vlog)
			lse_store_f32x8(mut out_f32, base + j + 8, (lse_load_f32x8(in_f32, base + j + 8) - vmax) - vlog)
		}
		for ; j + 8 <= n; j += 8 {
			lse_store_f32x8(mut out_f32, base + j, (lse_load_f32x8(in_f32, base + j) - vmax) - vlog)
		}
		for ; j < n; j++ {
			out_f32[base + j] = (in_f32[base + j] - max_val) - log_sum
		}
	}
}

// log_softmax computes log(softmax(t)) along `axis` for f32 or f64 tensors,
// returning a new row-major tensor of identical shape.
//
// Contract:
// - Supports positive and negative axes; rejects 0-D tensors and out-of-bounds
//   axes. Empty tensors return an empty tensor of the same shape.
// - Subtracts the slice maximum before forming the shifted log1p normalizer so
//   shifted logits (e.g. [1e20, 1e20]) and tiny tails (e.g. [0, -40]) remain
//   accurate.
// - NaN propagates across the slice; +inf gives 0 at the first +inf and -inf
//   elsewhere; all -inf gives all NaN.
pub fn (t &Tensor[T]) log_softmax[T](axis int) !&Tensor[T] {
	$if T is f32 || T is f64 {
		rank := t.rank()
		if rank == 0 {
			return error('log_softmax: cannot apply along an axis of a 0-D tensor')
		}
		na := if axis < 0 { axis + rank } else { axis }
		if na < 0 || na >= rank {
			return error('log_softmax: axis ${axis} out of bounds for rank ${rank}')
		}
		checked_shape_size(t.shape, 'log_softmax')!
		mut result := empty_uninitialized_float[T](t.shape.clone(), memory: .row_major)
		axis_len := t.shape[na]
		if result.size == 0 || axis_len == 0 {
			return result
		}
		// Fast path: dense row-major last axis
		if na == rank - 1 && is_dense_linear(t) {
			rows := result.size / axis_len
			$if T is f32 {
				if axis_len >= 8 {
					in_f32 := unsafe { *(&[]f32(voidptr(&t.data.data))) }
					mut out_f32 := unsafe { *(&[]f32(voidptr(&result.data.data))) }
					log_softmax_last_axis_f32_simd(in_f32, rows, axis_len, mut out_f32)
					return result
				}
			}
			mut in_buf := []f64{len: axis_len}
			mut out_buf := []f64{len: axis_len}
			for r in 0 .. rows {
				base := r * axis_len
				for c in 0 .. axis_len {
					in_buf[c] = f64(t.data.data[base + c])
				}
				log_softmax_slice(in_buf, mut out_buf)
				for c in 0 .. axis_len {
					result.data.data[base + c] = T(out_buf[c])
				}
			}
			return result
		}
		// General strided path along arbitrary axis
		mut outer_axes := []int{cap: rank - 1}
		mut outer_dims := []int{cap: rank - 1}
		mut outer_count := 1
		for ax in 0 .. rank {
			if ax != na {
				outer_axes << ax
				outer_dims << t.shape[ax]
				outer_count *= t.shape[ax]
			}
		}
		mut coord := []int{len: rank}
		mut in_buf := []f64{len: axis_len}
		mut out_buf := []f64{len: axis_len}
		for o in 0 .. outer_count {
			mut rem := o
			for i := outer_axes.len - 1; i >= 0; i-- {
				d := outer_dims[i]
				coord[outer_axes[i]] = rem % d
				rem /= d
			}
			for c in 0 .. axis_len {
				coord[na] = c
				in_buf[c] = f64(t.get(coord))
			}
			log_softmax_slice(in_buf, mut out_buf)
			for c in 0 .. axis_len {
				coord[na] = c
				result.set(coord, T(out_buf[c]))
			}
		}
		return result
	} $else {
		return error('log_softmax requires f32 or f64 tensors')
	}
}
