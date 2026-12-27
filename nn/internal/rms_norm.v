module internal

import math
import simd
import vtl

// rms_norm_forward normalizes each trailing normalized_shape block by its root
// mean square and optionally applies a per-element weight.
pub fn rms_norm_forward[T](input &vtl.Tensor[T], weight &vtl.Tensor[T], normalized_shape []int, eps f64) !&vtl.Tensor[T] {
	normalized_size := rms_norm_validate(input, weight, normalized_shape, eps)!
	has_weight := weight != unsafe { nil }
	mut output := &vtl.Tensor[T](unsafe { nil })
	$if T is f32 || T is f64 {
		output = vtl.empty_uninitialized_float[T](input.shape, memory: .row_major)
	} $else {
		output = vtl.empty[T](input.shape, memory: .row_major)
	}
	if input.size == 0 {
		return output
	}
	if input.is_row_major_contiguous() && input.data.data.len == input.size
		&& (!has_weight || (weight.is_row_major_contiguous() && weight.data.data.len == weight.size)) {
		weight_data := if has_weight { weight.data.data } else { []T{} }
		rms_norm_forward_contiguous[T](input.data.data, weight_data, has_weight, normalized_size,
			eps, mut output.data.data)
		return output
	}
	input_data := input.to_array()
	weight_data := if has_weight { weight.to_array() } else { []T{} }
	if input_data.len > 0 {
		rms_norm_forward_contiguous[T](input_data, weight_data, has_weight, normalized_size, eps, mut
			output.data.data)
	}
	return output
}

@[direct_array_access; inline]
fn rms_load_f32x8(src []f32, offset int) simd.F32x8 {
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
fn rms_store_f32x8(mut dst []f32, offset int, v simd.F32x8) {
	$if @BACKEND == 'c' {
		unsafe {
			C.memcpy(&f32(dst.data) + offset, &v, 32)
		}
	} $else {
		v.store_at(mut dst, offset)
	}
}

@[direct_array_access; inline]
fn rms_load_f64x4(src []f64, offset int) simd.F64x4 {
	$if @BACKEND == 'c' {
		mut r := simd.F64x4{}
		unsafe {
			C.memcpy(&r, &f64(src.data) + offset, 32)
		}
		return r
	} $else {
		return simd.load_f64x4_at(src, offset)
	}
}

@[direct_array_access; inline]
fn rms_store_f64x4(mut dst []f64, offset int, v simd.F64x4) {
	$if @BACKEND == 'c' {
		unsafe {
			C.memcpy(&f64(dst.data) + offset, &v, 32)
		}
	} $else {
		v.store_at(mut dst, offset)
	}
}

@[direct_array_access]
fn rms_norm_forward_f32_simd(in_f32 []f32, w_f32 []f32, has_weight bool, normalized_size int, eps f64, mut out_f32 []f32) {
	blocks := in_f32.len / normalized_size
	if blocks == 0 || out_f32.len < blocks * normalized_size
		|| (has_weight && w_f32.len < normalized_size) {
		return
	}
	inv_n := 1.0 / f64(normalized_size)
	// Fast single-pass register-resident path for common Transformer head_dim = 64.
	// Keeps x0..x7 live in YMM registers and avoids any function call in the hot loop.
	if normalized_size == 64 {
		if has_weight {
			for block in 0 .. blocks {
				base := block * 64
				x0 := rms_load_f32x8(in_f32, base)
				x1 := rms_load_f32x8(in_f32, base + 8)
				x2 := rms_load_f32x8(in_f32, base + 16)
				x3 := rms_load_f32x8(in_f32, base + 24)
				x4 := rms_load_f32x8(in_f32, base + 32)
				x5 := rms_load_f32x8(in_f32, base + 40)
				x6 := rms_load_f32x8(in_f32, base + 48)
				x7 := rms_load_f32x8(in_f32, base + 56)
				sa := (((x0 * x0 + x4 * x4) + (x1 * x1 + x5 * x5)) +
					((x2 * x2 + x6 * x6) + (x3 * x3 + x7 * x7))).to_array()
				mut sq64 := f64(((sa[0] + sa[4]) + (sa[1] + sa[5])) +
					((sa[2] + sa[6]) + (sa[3] + sa[7])))
				if !math.is_finite(sq64) {
					sq64 = 0.0
					for j in 0 .. 64 {
						v := f64(in_f32[base + j])
						sq64 += v * v
					}
				}
				inv_rms := f32(1.0 / math.sqrt(sq64 * inv_n + eps))
				v_inv := simd.splat_f32x8(inv_rms)
				rms_store_f32x8(mut out_f32, base, (x0 * v_inv) * rms_load_f32x8(w_f32, 0))
				rms_store_f32x8(mut out_f32, base + 8, (x1 * v_inv) * rms_load_f32x8(w_f32, 8))
				rms_store_f32x8(mut out_f32, base + 16, (x2 * v_inv) * rms_load_f32x8(w_f32, 16))
				rms_store_f32x8(mut out_f32, base + 24, (x3 * v_inv) * rms_load_f32x8(w_f32, 24))
				rms_store_f32x8(mut out_f32, base + 32, (x4 * v_inv) * rms_load_f32x8(w_f32, 32))
				rms_store_f32x8(mut out_f32, base + 40, (x5 * v_inv) * rms_load_f32x8(w_f32, 40))
				rms_store_f32x8(mut out_f32, base + 48, (x6 * v_inv) * rms_load_f32x8(w_f32, 48))
				rms_store_f32x8(mut out_f32, base + 56, (x7 * v_inv) * rms_load_f32x8(w_f32, 56))
			}
		} else {
			for block in 0 .. blocks {
				base := block * 64
				x0 := rms_load_f32x8(in_f32, base)
				x1 := rms_load_f32x8(in_f32, base + 8)
				x2 := rms_load_f32x8(in_f32, base + 16)
				x3 := rms_load_f32x8(in_f32, base + 24)
				x4 := rms_load_f32x8(in_f32, base + 32)
				x5 := rms_load_f32x8(in_f32, base + 40)
				x6 := rms_load_f32x8(in_f32, base + 48)
				x7 := rms_load_f32x8(in_f32, base + 56)
				sa := (((x0 * x0 + x4 * x4) + (x1 * x1 + x5 * x5)) +
					((x2 * x2 + x6 * x6) + (x3 * x3 + x7 * x7))).to_array()
				mut sq64 := f64(((sa[0] + sa[4]) + (sa[1] + sa[5])) +
					((sa[2] + sa[6]) + (sa[3] + sa[7])))
				if !math.is_finite(sq64) {
					sq64 = 0.0
					for j in 0 .. 64 {
						v := f64(in_f32[base + j])
						sq64 += v * v
					}
				}
				inv_rms := f32(1.0 / math.sqrt(sq64 * inv_n + eps))
				v_inv := simd.splat_f32x8(inv_rms)
				rms_store_f32x8(mut out_f32, base, x0 * v_inv)
				rms_store_f32x8(mut out_f32, base + 8, x1 * v_inv)
				rms_store_f32x8(mut out_f32, base + 16, x2 * v_inv)
				rms_store_f32x8(mut out_f32, base + 24, x3 * v_inv)
				rms_store_f32x8(mut out_f32, base + 32, x4 * v_inv)
				rms_store_f32x8(mut out_f32, base + 40, x5 * v_inv)
				rms_store_f32x8(mut out_f32, base + 48, x6 * v_inv)
				rms_store_f32x8(mut out_f32, base + 56, x7 * v_inv)
			}
		}
		return
	}
	for block in 0 .. blocks {
		base := block * normalized_size
		mut acc0 := simd.splat_f32x8(0.0)
		mut acc1 := simd.splat_f32x8(0.0)
		mut acc2 := simd.splat_f32x8(0.0)
		mut acc3 := simd.splat_f32x8(0.0)
		mut i := 0
		for ; i + 32 <= normalized_size; i += 32 {
			v0 := rms_load_f32x8(in_f32, base + i)
			v1 := rms_load_f32x8(in_f32, base + i + 8)
			v2 := rms_load_f32x8(in_f32, base + i + 16)
			v3 := rms_load_f32x8(in_f32, base + i + 24)
			acc0 = acc0 + v0 * v0
			acc1 = acc1 + v1 * v1
			acc2 = acc2 + v2 * v2
			acc3 = acc3 + v3 * v3
		}
		for ; i + 16 <= normalized_size; i += 16 {
			v0 := rms_load_f32x8(in_f32, base + i)
			v1 := rms_load_f32x8(in_f32, base + i + 8)
			acc0 = acc0 + v0 * v0
			acc1 = acc1 + v1 * v1
		}
		for ; i + 8 <= normalized_size; i += 8 {
			v0 := rms_load_f32x8(in_f32, base + i)
			acc0 = acc0 + v0 * v0
		}
		sum_arr := ((acc0 + acc1) + (acc2 + acc3)).to_array()
		mut square_sum := f64(((sum_arr[0] + sum_arr[4]) + (sum_arr[1] + sum_arr[5])) +
			((sum_arr[2] + sum_arr[6]) + (sum_arr[3] + sum_arr[7])))
		for ; i < normalized_size; i++ {
			v := f64(in_f32[base + i])
			square_sum += v * v
		}
		if !math.is_finite(square_sum) {
			square_sum = 0.0
			for j in 0 .. normalized_size {
				v := f64(in_f32[base + j])
				square_sum += v * v
			}
		}
		inv_rms := f32(1.0 / math.sqrt(square_sum * inv_n + eps))
		v_inv := simd.splat_f32x8(inv_rms)
		if has_weight {
			mut j := 0
			for ; j + 16 <= normalized_size; j += 16 {
				x0 := rms_load_f32x8(in_f32, base + j)
				x1 := rms_load_f32x8(in_f32, base + j + 8)
				w0 := rms_load_f32x8(w_f32, j)
				w1 := rms_load_f32x8(w_f32, j + 8)
				rms_store_f32x8(mut out_f32, base + j, (x0 * v_inv) * w0)
				rms_store_f32x8(mut out_f32, base + j + 8, (x1 * v_inv) * w1)
			}
			for ; j + 8 <= normalized_size; j += 8 {
				x0 := rms_load_f32x8(in_f32, base + j)
				w0 := rms_load_f32x8(w_f32, j)
				rms_store_f32x8(mut out_f32, base + j, (x0 * v_inv) * w0)
			}
			for ; j < normalized_size; j++ {
				out_f32[base + j] = in_f32[base + j] * inv_rms * w_f32[j]
			}
		} else {
			mut j := 0
			for ; j + 16 <= normalized_size; j += 16 {
				x0 := rms_load_f32x8(in_f32, base + j)
				x1 := rms_load_f32x8(in_f32, base + j + 8)
				rms_store_f32x8(mut out_f32, base + j, x0 * v_inv)
				rms_store_f32x8(mut out_f32, base + j + 8, x1 * v_inv)
			}
			for ; j + 8 <= normalized_size; j += 8 {
				x0 := rms_load_f32x8(in_f32, base + j)
				rms_store_f32x8(mut out_f32, base + j, x0 * v_inv)
			}
			for ; j < normalized_size; j++ {
				out_f32[base + j] = in_f32[base + j] * inv_rms
			}
		}
	}
}

@[direct_array_access]
fn rms_norm_forward_f64_simd(in_f64 []f64, w_f64 []f64, has_weight bool, normalized_size int, eps f64, mut out_f64 []f64) {
	blocks := in_f64.len / normalized_size
	if blocks == 0 || out_f64.len < blocks * normalized_size
		|| (has_weight && w_f64.len < normalized_size) {
		return
	}
	inv_n := 1.0 / f64(normalized_size)
	for block in 0 .. blocks {
		base := block * normalized_size
		mut acc0 := simd.splat_f64x4(0.0)
		mut acc1 := simd.splat_f64x4(0.0)
		mut i := 0
		for ; i + 8 <= normalized_size; i += 8 {
			v0 := rms_load_f64x4(in_f64, base + i)
			v1 := rms_load_f64x4(in_f64, base + i + 4)
			acc0 = acc0 + v0 * v0
			acc1 = acc1 + v1 * v1
		}
		for ; i + 4 <= normalized_size; i += 4 {
			v0 := rms_load_f64x4(in_f64, base + i)
			acc0 = acc0 + v0 * v0
		}
		sum_arr := (acc0 + acc1).to_array()
		mut square_sum := (sum_arr[0] + sum_arr[1]) + (sum_arr[2] + sum_arr[3])
		for ; i < normalized_size; i++ {
			v := in_f64[base + i]
			square_sum += v * v
		}
		inv_rms := 1.0 / math.sqrt(square_sum * inv_n + eps)
		v_inv := simd.splat_f64x4(inv_rms)
		if has_weight {
			mut j := 0
			for ; j + 8 <= normalized_size; j += 8 {
				x0 := rms_load_f64x4(in_f64, base + j)
				x1 := rms_load_f64x4(in_f64, base + j + 4)
				w0 := rms_load_f64x4(w_f64, j)
				w1 := rms_load_f64x4(w_f64, j + 4)
				rms_store_f64x4(mut out_f64, base + j, (x0 * v_inv) * w0)
				rms_store_f64x4(mut out_f64, base + j + 4, (x1 * v_inv) * w1)
			}
			for ; j + 4 <= normalized_size; j += 4 {
				x0 := rms_load_f64x4(in_f64, base + j)
				w0 := rms_load_f64x4(w_f64, j)
				rms_store_f64x4(mut out_f64, base + j, (x0 * v_inv) * w0)
			}
			for ; j < normalized_size; j++ {
				out_f64[base + j] = in_f64[base + j] * inv_rms * w_f64[j]
			}
		} else {
			mut j := 0
			for ; j + 8 <= normalized_size; j += 8 {
				x0 := rms_load_f64x4(in_f64, base + j)
				x1 := rms_load_f64x4(in_f64, base + j + 4)
				rms_store_f64x4(mut out_f64, base + j, x0 * v_inv)
				rms_store_f64x4(mut out_f64, base + j + 4, x1 * v_inv)
			}
			for ; j + 4 <= normalized_size; j += 4 {
				x0 := rms_load_f64x4(in_f64, base + j)
				rms_store_f64x4(mut out_f64, base + j, x0 * v_inv)
			}
			for ; j < normalized_size; j++ {
				out_f64[base + j] = in_f64[base + j] * inv_rms
			}
		}
	}
}

@[direct_array_access]
fn rms_norm_forward_contiguous[T](input_data []T, weight_data []T, has_weight bool, normalized_size int, eps f64, mut out_data []T) {
	$if T is f32 {
		in_f32 := unsafe { *(&[]f32(voidptr(&input_data))) }
		w_f32 := unsafe { *(&[]f32(voidptr(&weight_data))) }
		mut out_f32 := unsafe { *(&[]f32(voidptr(&out_data))) }
		rms_norm_forward_f32_simd(in_f32, w_f32, has_weight, normalized_size, eps, mut out_f32)
	} $else $if T is f64 {
		in_f64 := unsafe { *(&[]f64(voidptr(&input_data))) }
		w_f64 := unsafe { *(&[]f64(voidptr(&weight_data))) }
		mut out_f64 := unsafe { *(&[]f64(voidptr(&out_data))) }
		rms_norm_forward_f64_simd(in_f64, w_f64, has_weight, normalized_size, eps, mut out_f64)
	} $else {
		blocks := input_data.len / normalized_size
		for block in 0 .. blocks {
			mut square_sum := 0.0
			base := block * normalized_size
			for i in 0 .. normalized_size {
				value := f64(input_data[base + i])
				square_sum += value * value
			}
			inv_rms := 1.0 / math.sqrt(square_sum / f64(normalized_size) + eps)
			for i in 0 .. normalized_size {
				weight_value := if has_weight { f64(weight_data[i]) } else { 1.0 }
				out_data[base + i] = vtl.cast[T](f64(input_data[base + i]) * inv_rms * weight_value)
			}
		}
	}
}

// rms_norm_backward computes input and optional per-element weight gradients.
@[direct_array_access]
pub fn rms_norm_backward[T](gradient &vtl.Tensor[T], input &vtl.Tensor[T], weight &vtl.Tensor[T], normalized_shape []int, eps f64) ![]&vtl.Tensor[T] {
	normalized_size := rms_norm_validate(input, weight, normalized_shape, eps)!
	if gradient.shape != input.shape {
		return error('rms_norm_backward: gradient shape must match input shape')
	}
	has_weight := weight != unsafe { nil }
	input_data := if input.is_row_major_contiguous() && input.data.data.len == input.size {
		input.data.data
	} else {
		input.to_array()
	}
	gradient_data := if gradient.is_row_major_contiguous() && gradient.data.data.len == gradient.size {
		gradient.data.data
	} else {
		gradient.to_array()
	}
	weight_data := if !has_weight {
		[]T{}
	} else if weight.is_row_major_contiguous() && weight.data.data.len == weight.size {
		weight.data.data
	} else {
		weight.to_array()
	}
	mut dx_tensor := vtl.empty[T](input.shape, memory: .row_major)
	mut dweight := []f64{len: normalized_size}
	for block in 0 .. input_data.len / normalized_size {
		base := block * normalized_size
		mut square_sum := 0.0
		for i in 0 .. normalized_size {
			value := f64(input_data[base + i])
			square_sum += value * value
		}
		inv_rms := 1.0 / math.sqrt(square_sum / f64(normalized_size) + eps)
		mut weighted_dot := 0.0
		for i in 0 .. normalized_size {
			value := f64(input_data[base + i])
			upstream := f64(gradient_data[base + i])
			weight_value := if has_weight { f64(weight_data[i]) } else { 1.0 }
			weighted_dot += upstream * weight_value * value
			dweight[i] += upstream * value * inv_rms
		}
		correction := inv_rms * inv_rms * inv_rms * weighted_dot / f64(normalized_size)
		for i in 0 .. normalized_size {
			upstream := f64(gradient_data[base + i])
			weight_value := if has_weight { f64(weight_data[i]) } else { 1.0 }
			dx_tensor.data.data[base + i] = vtl.cast[T](inv_rms * upstream * weight_value - f64(input_data[base + i]) * correction)
		}
	}
	mut gradients := [dx_tensor]
	if has_weight {
		mut dw_tensor := vtl.empty[T](normalized_shape, memory: .row_major)
		for i in 0 .. normalized_size {
			dw_tensor.data.data[i] = vtl.cast[T](dweight[i])
		}
		gradients << dw_tensor
	}
	return gradients
}

fn rms_norm_validate[T](input &vtl.Tensor[T], weight &vtl.Tensor[T], normalized_shape []int, eps f64) !int {
	if normalized_shape.len == 0 || normalized_shape.len > input.shape.len {
		return error('rms_norm: normalized_shape must contain between one and input rank dimensions')
	}
	if !math.is_finite(eps) || eps < 0 {
		return error('rms_norm: eps must be finite and non-negative')
	}
	mut normalized_size := 1
	for i, dim in normalized_shape {
		if dim <= 0 || input.shape[input.shape.len - normalized_shape.len + i] != dim {
			return error('rms_norm: normalized_shape must match the trailing input dimensions')
		}
		if normalized_size > max_int / dim {
			return error('rms_norm: normalized_shape size overflows int')
		}
		normalized_size *= dim
	}
	if weight != unsafe { nil } && weight.shape != normalized_shape {
		return error('rms_norm: weight shape must match normalized_shape')
	}
	if input.size % normalized_size != 0 {
		return error('rms_norm: input size must be divisible by normalized_shape size')
	}
	return normalized_size
}
