module internal

import math
import simd
import vtl

// layer_norm_forward computes layer normalization over all input elements.
// gamma, beta: optional affine parameters matching the normalized trailing shape
pub fn layer_norm_forward[T](input &vtl.Tensor[T], gamma &vtl.Tensor[T], beta &vtl.Tensor[T], eps f64) !&vtl.Tensor[T] {
	normalized_shape := layer_norm_default_shape(input, gamma, beta)
	return layer_norm_forward_shape[T](input, gamma, beta, normalized_shape, eps)
}

@[direct_array_access]
fn layer_norm_forward_f32_simd(in_f32 []f32, g_f32 []f32, b_f32 []f32, has_gamma bool, has_beta bool, normalized_size int, eps f64, mut out_f32 []f32) {
	groups := in_f32.len / normalized_size
	if groups == 0 || out_f32.len < groups * normalized_size
		|| (has_gamma && g_f32.len < normalized_size)
		|| (has_beta && b_f32.len < normalized_size) {
		return
	}
	inv_n := 1.0 / f64(normalized_size)
	for group in 0 .. groups {
		base := group * normalized_size
		mut s0 := simd.splat_f32x8(0.0)
		mut s1 := simd.splat_f32x8(0.0)
		mut i := 0
		for ; i + 16 <= normalized_size; i += 16 {
			s0 = s0 + rms_load_f32x8(in_f32, base + i)
			s1 = s1 + rms_load_f32x8(in_f32, base + i + 8)
		}
		for ; i + 8 <= normalized_size; i += 8 {
			s0 = s0 + rms_load_f32x8(in_f32, base + i)
		}
		s_arr := (s0 + s1).to_array()
		mut mean_sum := ((f64(s_arr[0]) + f64(s_arr[1])) + (f64(s_arr[2]) + f64(s_arr[3]))) +
			((f64(s_arr[4]) + f64(s_arr[5])) + (f64(s_arr[6]) + f64(s_arr[7])))
		for ; i < normalized_size; i++ {
			mean_sum += f64(in_f32[base + i])
		}
		mean := f32(mean_sum * inv_n)
		v_mean := simd.splat_f32x8(mean)

		mut v0 := simd.splat_f32x8(0.0)
		mut v1 := simd.splat_f32x8(0.0)
		mut k := 0
		for ; k + 16 <= normalized_size; k += 16 {
			d0 := rms_load_f32x8(in_f32, base + k) - v_mean
			d1 := rms_load_f32x8(in_f32, base + k + 8) - v_mean
			v0 = v0 + d0 * d0
			v1 = v1 + d1 * d1
		}
		for ; k + 8 <= normalized_size; k += 8 {
			d0 := rms_load_f32x8(in_f32, base + k) - v_mean
			v0 = v0 + d0 * d0
		}
		v_arr := (v0 + v1).to_array()
		mut var_sum := ((f64(v_arr[0]) + f64(v_arr[1])) + (f64(v_arr[2]) + f64(v_arr[3]))) +
			((f64(v_arr[4]) + f64(v_arr[5])) + (f64(v_arr[6]) + f64(v_arr[7])))
		for ; k < normalized_size; k++ {
			diff := f64(in_f32[base + k]) - f64(mean)
			var_sum += diff * diff
		}
		if !math.is_finite(var_sum) {
			mean_f64 := mean_sum * inv_n
			var_sum = 0.0
			for j in 0 .. normalized_size {
				diff := f64(in_f32[base + j]) - mean_f64
				var_sum += diff * diff
			}
		}
		inv_std := f32(1.0 / math.sqrt(var_sum * inv_n + eps))
		v_inv := simd.splat_f32x8(inv_std)

		mut j := 0
		if has_gamma && has_beta {
			for ; j + 16 <= normalized_size; j += 16 {
				n0 := (rms_load_f32x8(in_f32, base + j) - v_mean) * v_inv
				n1 := (rms_load_f32x8(in_f32, base + j + 8) - v_mean) * v_inv
				rms_store_f32x8(mut out_f32, base + j, n0 * rms_load_f32x8(g_f32, j) +
					rms_load_f32x8(b_f32, j))
				rms_store_f32x8(mut out_f32, base + j + 8, n1 * rms_load_f32x8(g_f32, j + 8) +
					rms_load_f32x8(b_f32, j + 8))
			}
			for ; j + 8 <= normalized_size; j += 8 {
				n0 := (rms_load_f32x8(in_f32, base + j) - v_mean) * v_inv
				rms_store_f32x8(mut out_f32, base + j, n0 * rms_load_f32x8(g_f32, j) +
					rms_load_f32x8(b_f32, j))
			}
			for ; j < normalized_size; j++ {
				out_f32[base + j] = (in_f32[base + j] - mean) * inv_std * g_f32[j] + b_f32[j]
			}
		} else if has_gamma {
			for ; j + 8 <= normalized_size; j += 8 {
				n0 := (rms_load_f32x8(in_f32, base + j) - v_mean) * v_inv
				rms_store_f32x8(mut out_f32, base + j, n0 * rms_load_f32x8(g_f32, j))
			}
			for ; j < normalized_size; j++ {
				out_f32[base + j] = (in_f32[base + j] - mean) * inv_std * g_f32[j]
			}
		} else if has_beta {
			for ; j + 8 <= normalized_size; j += 8 {
				n0 := (rms_load_f32x8(in_f32, base + j) - v_mean) * v_inv
				rms_store_f32x8(mut out_f32, base + j, n0 + rms_load_f32x8(b_f32, j))
			}
			for ; j < normalized_size; j++ {
				out_f32[base + j] = (in_f32[base + j] - mean) * inv_std + b_f32[j]
			}
		} else {
			for ; j + 8 <= normalized_size; j += 8 {
				rms_store_f32x8(mut out_f32, base + j, (rms_load_f32x8(in_f32, base + j) - v_mean) * v_inv)
			}
			for ; j < normalized_size; j++ {
				out_f32[base + j] = (in_f32[base + j] - mean) * inv_std
			}
		}
	}
}

@[direct_array_access]
fn layer_norm_forward_f64_simd(in_f64 []f64, g_f64 []f64, b_f64 []f64, has_gamma bool, has_beta bool, normalized_size int, eps f64, mut out_f64 []f64) {
	groups := in_f64.len / normalized_size
	if groups == 0 || out_f64.len < groups * normalized_size
		|| (has_gamma && g_f64.len < normalized_size)
		|| (has_beta && b_f64.len < normalized_size) {
		return
	}
	inv_n := 1.0 / f64(normalized_size)
	for group in 0 .. groups {
		base := group * normalized_size
		mut s0 := simd.splat_f64x4(0.0)
		mut s1 := simd.splat_f64x4(0.0)
		mut i := 0
		for ; i + 8 <= normalized_size; i += 8 {
			s0 = s0 + rms_load_f64x4(in_f64, base + i)
			s1 = s1 + rms_load_f64x4(in_f64, base + i + 4)
		}
		for ; i + 4 <= normalized_size; i += 4 {
			s0 = s0 + rms_load_f64x4(in_f64, base + i)
		}
		s_arr := (s0 + s1).to_array()
		mut mean_sum := (s_arr[0] + s_arr[1]) + (s_arr[2] + s_arr[3])
		for ; i < normalized_size; i++ {
			mean_sum += in_f64[base + i]
		}
		mean := mean_sum * inv_n
		v_mean := simd.splat_f64x4(mean)

		mut v0 := simd.splat_f64x4(0.0)
		mut v1 := simd.splat_f64x4(0.0)
		mut k := 0
		for ; k + 8 <= normalized_size; k += 8 {
			d0 := rms_load_f64x4(in_f64, base + k) - v_mean
			d1 := rms_load_f64x4(in_f64, base + k + 4) - v_mean
			v0 = v0 + d0 * d0
			v1 = v1 + d1 * d1
		}
		for ; k + 4 <= normalized_size; k += 4 {
			d0 := rms_load_f64x4(in_f64, base + k) - v_mean
			v0 = v0 + d0 * d0
		}
		v_arr := (v0 + v1).to_array()
		mut var_sum := (v_arr[0] + v_arr[1]) + (v_arr[2] + v_arr[3])
		for ; k < normalized_size; k++ {
			diff := in_f64[base + k] - mean
			var_sum += diff * diff
		}
		inv_std := 1.0 / math.sqrt(var_sum * inv_n + eps)
		v_inv := simd.splat_f64x4(inv_std)

		mut j := 0
		if has_gamma && has_beta {
			for ; j + 4 <= normalized_size; j += 4 {
				n0 := (rms_load_f64x4(in_f64, base + j) - v_mean) * v_inv
				rms_store_f64x4(mut out_f64, base + j, n0 * rms_load_f64x4(g_f64, j) +
					rms_load_f64x4(b_f64, j))
			}
			for ; j < normalized_size; j++ {
				out_f64[base + j] = (in_f64[base + j] - mean) * inv_std * g_f64[j] + b_f64[j]
			}
		} else if has_gamma {
			for ; j + 4 <= normalized_size; j += 4 {
				n0 := (rms_load_f64x4(in_f64, base + j) - v_mean) * v_inv
				rms_store_f64x4(mut out_f64, base + j, n0 * rms_load_f64x4(g_f64, j))
			}
			for ; j < normalized_size; j++ {
				out_f64[base + j] = (in_f64[base + j] - mean) * inv_std * g_f64[j]
			}
		} else if has_beta {
			for ; j + 4 <= normalized_size; j += 4 {
				n0 := (rms_load_f64x4(in_f64, base + j) - v_mean) * v_inv
				rms_store_f64x4(mut out_f64, base + j, n0 + rms_load_f64x4(b_f64, j))
			}
			for ; j < normalized_size; j++ {
				out_f64[base + j] = (in_f64[base + j] - mean) * inv_std + b_f64[j]
			}
		} else {
			for ; j + 4 <= normalized_size; j += 4 {
				rms_store_f64x4(mut out_f64, base + j, (rms_load_f64x4(in_f64, base + j) - v_mean) * v_inv)
			}
			for ; j < normalized_size; j++ {
				out_f64[base + j] = (in_f64[base + j] - mean) * inv_std
			}
		}
	}
}

// layer_norm_forward_shape normalizes independently over each trailing block
// described by normalized_shape, matching the LayerNorm definition used by
// PyTorch. Affine parameters have exactly normalized_shape and are broadcast
// over all leading dimensions.
pub fn layer_norm_forward_shape[T](input &vtl.Tensor[T], gamma &vtl.Tensor[T], beta &vtl.Tensor[T], normalized_shape []int, eps f64) !&vtl.Tensor[T] {
	normalized_size := layer_norm_validate(input, gamma, beta, normalized_shape, eps)!
	has_gamma := gamma != unsafe { nil }
	has_beta := beta != unsafe { nil }
	$if T is f32 || T is f64 {
		if input.is_row_major_contiguous() && input.data.data.len == input.size
			&& (!has_gamma || (gamma.is_row_major_contiguous() && gamma.data.data.len == gamma.size))
			&& (!has_beta || (beta.is_row_major_contiguous() && beta.data.data.len == beta.size)) {
			mut output := vtl.empty_uninitialized_float[T](input.shape, memory: .row_major)
			if input.size == 0 {
				return output
			}
			gamma_data := if has_gamma { gamma.data.data } else { []T{} }
			beta_data := if has_beta { beta.data.data } else { []T{} }
			$if T is f32 {
				in_f32 := unsafe { *(&[]f32(voidptr(&input.data.data))) }
				g_f32 := unsafe { *(&[]f32(voidptr(&gamma_data))) }
				b_f32 := unsafe { *(&[]f32(voidptr(&beta_data))) }
				mut out_f32 := unsafe { *(&[]f32(voidptr(&output.data.data))) }
				layer_norm_forward_f32_simd(in_f32, g_f32, b_f32, has_gamma, has_beta,
					normalized_size, eps, mut out_f32)
			} $else {
				in_f64 := unsafe { *(&[]f64(voidptr(&input.data.data))) }
				g_f64 := unsafe { *(&[]f64(voidptr(&gamma_data))) }
				b_f64 := unsafe { *(&[]f64(voidptr(&beta_data))) }
				mut out_f64 := unsafe { *(&[]f64(voidptr(&output.data.data))) }
				layer_norm_forward_f64_simd(in_f64, g_f64, b_f64, has_gamma, has_beta,
					normalized_size, eps, mut out_f64)
			}
			return output
		}
	}
	group_count := input.size / normalized_size
	mut output := vtl.zeros_like[T](input)
	for group in 0 .. group_count {
		start := group * normalized_size
		mut mean := 0.0
		for offset in 0 .. normalized_size {
			mean += f64(input.get_nth(start + offset))
		}
		mean /= f64(normalized_size)

		mut variance := 0.0
		for offset in 0 .. normalized_size {
			diff := f64(input.get_nth(start + offset)) - mean
			variance += diff * diff
		}
		variance /= f64(normalized_size)
		inv_std := 1.0 / math.sqrt(variance + eps)

		for offset in 0 .. normalized_size {
			index := start + offset
			mut value := (f64(input.get_nth(index)) - mean) * inv_std
			if has_gamma {
				value *= f64(gamma.get_nth(offset))
			}
			if has_beta {
				value += f64(beta.get_nth(offset))
			}
			output.set_nth(index, vtl.cast[T](value))
		}
	}
	return output
}

// layer_norm_backward computes gradients using the full input shape as the
// normalized shape, preserving the original low-level API behavior.
pub fn layer_norm_backward[T](gradient &vtl.Tensor[T], input &vtl.Tensor[T], gamma &vtl.Tensor[T], beta &vtl.Tensor[T], eps f64) ![]&vtl.Tensor[T] {
	normalized_shape := layer_norm_default_shape(input, gamma, beta)
	return layer_norm_backward_shape[T](gradient, input, gamma, beta, normalized_shape, eps)
}

// layer_norm_backward_shape computes input and affine gradients over trailing
// normalized_shape dimensions. Affine gradients reduce across leading groups.
pub fn layer_norm_backward_shape[T](gradient &vtl.Tensor[T], input &vtl.Tensor[T], gamma &vtl.Tensor[T], beta &vtl.Tensor[T], normalized_shape []int, eps f64) ![]&vtl.Tensor[T] {
	normalized_size := layer_norm_validate(input, gamma, beta, normalized_shape, eps)!
	if gradient.shape != input.shape {
		return error('layer_norm_backward: gradient shape must match input shape')
	}
	// The cuDNN path is FP32 and needs both affine parameters; other cases stay on the CPU.
	$if T is f32 {
		if gamma != unsafe { nil } && beta != unsafe { nil } && layer_norm_cudnn_eligible() {
			return layer_norm_backward_cuda_f32(gradient, input, gamma, eps, normalized_size)
		}
	}
	group_count := input.size / normalized_size
	mut dx_data := []f64{len: input.size}
	mut dgamma_data := if gamma != unsafe { nil } { []f64{len: normalized_size} } else { []f64{} }
	mut dbeta_data := if beta != unsafe { nil } { []f64{len: normalized_size} } else { []f64{} }

	for group in 0 .. group_count {
		start := group * normalized_size
		mut mean := 0.0
		for offset in 0 .. normalized_size {
			mean += f64(input.get_nth(start + offset))
		}
		mean /= f64(normalized_size)

		mut variance := 0.0
		for offset in 0 .. normalized_size {
			diff := f64(input.get_nth(start + offset)) - mean
			variance += diff * diff
		}
		variance /= f64(normalized_size)
		inv_std := 1.0 / math.sqrt(variance + eps)

		mut mean_scaled_gradient := 0.0
		mut mean_scaled_gradient_xhat := 0.0
		for offset in 0 .. normalized_size {
			index := start + offset
			xhat := (f64(input.get_nth(index)) - mean) * inv_std
			grad := f64(gradient.get_nth(index))
			gamma_value := if gamma != unsafe { nil } { f64(gamma.get_nth(offset)) } else { 1.0 }
			scaled_grad := grad * gamma_value
			mean_scaled_gradient += scaled_grad
			mean_scaled_gradient_xhat += scaled_grad * xhat
			if gamma != unsafe { nil } {
				dgamma_data[offset] += grad * xhat
			}
			if beta != unsafe { nil } {
				dbeta_data[offset] += grad
			}
		}
		mean_scaled_gradient /= f64(normalized_size)
		mean_scaled_gradient_xhat /= f64(normalized_size)

		for offset in 0 .. normalized_size {
			index := start + offset
			xhat := (f64(input.get_nth(index)) - mean) * inv_std
			scaled_grad := f64(gradient.get_nth(index)) * if gamma != unsafe { nil } {
				f64(gamma.get_nth(offset))
			} else {
				1.0
			}
			dx_data[index] = inv_std * (scaled_grad - mean_scaled_gradient - xhat * mean_scaled_gradient_xhat)
		}
	}

	dx := vtl.from_array(dx_data.map(vtl.cast[T](it)), input.shape)!
	if gamma != unsafe { nil } {
		dgamma := vtl.from_array(dgamma_data.map(vtl.cast[T](it)), normalized_shape)!
		if beta == unsafe { nil } {
			return [dx, dgamma]
		}
		dbeta := vtl.from_array(dbeta_data.map(vtl.cast[T](it)), normalized_shape)!
		return [dx, dgamma, dbeta]
	}
	if beta != unsafe { nil } {
		dbeta := vtl.from_array(dbeta_data.map(vtl.cast[T](it)), normalized_shape)!
		return [dx, dbeta]
	}
	return [dx]
}

fn layer_norm_default_shape[T](input &vtl.Tensor[T], gamma &vtl.Tensor[T], beta &vtl.Tensor[T]) []int {
	if gamma != unsafe { nil } {
		return gamma.shape.clone()
	}
	if beta != unsafe { nil } {
		return beta.shape.clone()
	}
	return input.shape.clone()
}

fn layer_norm_validate[T](input &vtl.Tensor[T], gamma &vtl.Tensor[T], beta &vtl.Tensor[T], normalized_shape []int, eps f64) !int {
	if normalized_shape.len == 0 || normalized_shape.len > input.rank() {
		return error('layer_norm: normalized_shape must contain between 1 and input rank dimensions')
	}
	if !math.is_finite(eps) || eps < 0.0 {
		return error('layer_norm: eps must be finite and non-negative')
	}
	mut normalized_size := 1
	start_axis := input.rank() - normalized_shape.len
	for i, dimension in normalized_shape {
		if dimension <= 0 || input.shape[start_axis + i] != dimension {
			return error('layer_norm: normalized_shape must match the trailing input dimensions')
		}
		if normalized_size > max_int / dimension {
			return error('layer_norm: normalized_shape size overflows int')
		}
		normalized_size *= dimension
	}
	if normalized_size <= 0 || input.size % normalized_size != 0 {
		return error('layer_norm: input size must be divisible by normalized shape size')
	}
	if gamma != unsafe { nil } && gamma.shape != normalized_shape {
		return error('layer_norm: gamma shape must match normalized_shape')
	}
	if beta != unsafe { nil } && beta.shape != normalized_shape {
		return error('layer_norm: beta shape must match normalized_shape')
	}
	return normalized_size
}
