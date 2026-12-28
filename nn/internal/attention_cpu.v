module internal

import math
import vtl

// AttentionForwardCache holds the output of multi-head attention and the intermediate
// tensors its backward pass needs. Every tensor is row-major contiguous.
pub struct AttentionForwardCache[T] {
pub:
	output       &vtl.Tensor[T] = unsafe { nil } // [batch, seq, embed]
	q            &vtl.Tensor[T] = unsafe { nil } // [batch, seq, embed]
	k            &vtl.Tensor[T] = unsafe { nil } // [batch, seq, embed]
	v            &vtl.Tensor[T] = unsafe { nil } // [batch, seq, embed]
	attn_weights &vtl.Tensor[T] = unsafe { nil } // [batch, heads, seq, seq]
	merged       &vtl.Tensor[T] = unsafe { nil } // [batch, seq, embed]
}

// attention_cpu_check validates the shapes shared by the forward and backward kernels.
fn attention_cpu_check[T](input &vtl.Tensor[T], w_q &vtl.Tensor[T], w_k &vtl.Tensor[T], w_v &vtl.Tensor[T], w_o &vtl.Tensor[T], num_heads int) ! {
	if input.shape.len != 3 {
		return error('attention: input must be [batch, seq_len, embed_dim]')
	}
	embed_dim := input.shape[2]
	if num_heads <= 0 || embed_dim <= 0 || embed_dim % num_heads != 0 {
		return error('attention: embed_dim must be positive and divisible by num_heads')
	}
	for weight in [w_q, w_k, w_v, w_o] {
		if weight.shape != [embed_dim, embed_dim] {
			return error('attention: projection weights must be [${embed_dim}, ${embed_dim}], got ${weight.shape}')
		}
	}
}

// attention_head_gather copies one head's `[seq, head_dim]` block out of row-major
// `[batch * seq, embed]` data.
@[direct_array_access]
fn attention_head_gather[T](src []T, row_start int, seq_len int, embed_dim int, col_start int, head_dim int, mut dst []T) {
	for i in 0 .. seq_len {
		src_off := (row_start + i) * embed_dim + col_start
		dst_off := i * head_dim
		for d in 0 .. head_dim {
			dst[dst_off + d] = src[src_off + d]
		}
	}
}

// attention_head_scatter writes one head's `[seq, head_dim]` block into row-major
// `[batch * seq, embed]` data.
@[direct_array_access]
fn attention_head_scatter[T](src []T, row_start int, seq_len int, embed_dim int, col_start int, head_dim int, mut dst []T) {
	for i in 0 .. seq_len {
		dst_off := (row_start + i) * embed_dim + col_start
		src_off := i * head_dim
		for d in 0 .. head_dim {
			dst[dst_off + d] = src[src_off + d]
		}
	}
}

// AttentionProduct names the three matrix products of the attention kernel.
enum AttentionProduct {
	nn // A[m, k] @ B[k, n]
	nt // A[m, k] @ B[n, k]^T
	tn // A[k, m]^T @ B[k, n]
}

// attention_not_finite reports whether `x` is NaN or an infinity.
@[inline]
fn attention_not_finite[T](x T) bool {
	return math.is_nan(f64(x)) || math.is_inf(f64(x), 0)
}

// attention_matmul stores `scale` times the product named by `kind` in `c`, a row-major
// `[m, n]` block. `a` and `b` are row-major with the shapes `AttentionProduct` gives.
//
// For a float `T`, BLAS sums in `T`. There a sum can overflow although the scaled result fits,
// and products of opposite sign can add +inf and -inf into NaN. An element that comes back NaN
// or infinite is therefore summed again in f64, scaled, and only then cast to `T`.
//
// For an integer `T` every element is summed and scaled in f64 and cast once, without BLAS. A
// sum can be outside the type's range while the scaled result fits, and a scale below 1, such
// as 1 / sqrt(head_dim), is 0 once cast to the type by itself.
@[direct_array_access]
fn attention_matmul[T](kind AttentionProduct, a []T, b []T, m int, n int, k int, scale f64, mut c []T) {
	$if T is $float {
		match kind {
			.nn { matmul_nn_blas[T](a, b, m, n, k, mut c) }
			.nt { matmul_nt_blas[T](a, b, m, n, k, mut c) }
			.tn { matmul_tn_blas[T](a, b, m, n, k, mut c) }
		}
		scale_t := vtl.cast[T](scale)
		for i in 0 .. m {
			for j in 0 .. n {
				if attention_not_finite[T](c[i * n + j]) {
					c[i * n + j] = attention_matmul_element_f64[T](kind, a, b, m, n, k, i, j, scale)
				} else if scale != 1.0 {
					c[i * n + j] *= scale_t
				}
			}
		}
	} $else {
		for i in 0 .. m {
			for j in 0 .. n {
				c[i * n + j] = attention_matmul_element_f64[T](kind, a, b, m, n, k, i, j, scale)
			}
		}
	}
}

// attention_matmul_element_f64 returns element `[i, j]` of `scale` times the product named by
// `kind`: the sum and the scaling are in f64, and the result is cast to `T` once.
@[direct_array_access]
fn attention_matmul_element_f64[T](kind AttentionProduct, a []T, b []T, m int, n int, k int, i int, j int, scale f64) T {
	mut sum := f64(0)
	for p in 0 .. k {
		a_value := if kind == .tn { a[p * m + i] } else { a[i * k + p] }
		b_value := if kind == .nt { b[j * k + p] } else { b[p * n + j] }
		sum += f64(a_value) * f64(b_value)
	}
	return vtl.cast[T](sum * scale)
}

// attention_softmax_row_f64 writes row `i` of the score gradient of one head into
// `d_scores`, with every sum in f64: `a * (d_a - sum(d_a * a))`, where `a` is the row of
// attention weights and `d_a = d_context[i] @ v_head^T` its gradient. `d_a` is scratch
// space of `seq_len` elements.
@[direct_array_access]
fn attention_softmax_row_f64[T](d_context []T, v_head []T, a []T, i int, seq_len int, head_dim int, mut d_a []f64, mut d_scores []T) {
	row := i * seq_len
	mut softmax_dot := f64(0)
	for j in 0 .. seq_len {
		mut sum := f64(0)
		for d in 0 .. head_dim {
			sum += f64(d_context[i * head_dim + d]) * f64(v_head[j * head_dim + d])
		}
		d_a[j] = sum
		softmax_dot += sum * f64(a[row + j])
	}
	for j in 0 .. seq_len {
		d_scores[row + j] = vtl.cast[T](f64(a[row + j]) * (d_a[j] - softmax_dot))
	}
}

// attention_cpu_forward computes scaled dot-product multi-head attention with BLAS GEMM.
//
// `input` is `[batch, seq, embed]`; each weight is `[embed, embed]` and projects as
// `x @ W`. Head `h` owns features `h * head_dim .. (h + 1) * head_dim`. Inputs may be
// strided views and are never modified. Every product goes through `attention_matmul`, so a
// sum that leaves the range of `T` gives the value its f64 sum has.
//
// Precision: every other sum is the BLAS sum in `T`. For f32 that is an f32 sum, so products
// that cancel can lose digits that an f64 sum keeps: 3e7 * 3e7 + 1 - 3e7 * 3e7 is 1 in f64,
// and in f32 it is 0 with the pure-V BLAS and about -5e6 with OpenBLAS.
@[direct_array_access]
pub fn attention_cpu_forward[T](input &vtl.Tensor[T], w_q &vtl.Tensor[T], w_k &vtl.Tensor[T], w_v &vtl.Tensor[T], w_o &vtl.Tensor[T], num_heads int) !AttentionForwardCache[T] {
	attention_cpu_check[T](input, w_q, w_k, w_v, w_o, num_heads)!
	batch, seq_len, embed_dim := input.shape[0], input.shape[1], input.shape[2]
	head_dim := embed_dim / num_heads
	rows := batch * seq_len
	shape := [batch, seq_len, embed_dim]
	weights_shape := [batch, num_heads, seq_len, seq_len]
	if rows == 0 {
		return AttentionForwardCache[T]{
			output:       vtl.zeros[T](shape)
			q:            vtl.zeros[T](shape)
			k:            vtl.zeros[T](shape)
			v:            vtl.zeros[T](shape)
			attn_weights: vtl.zeros[T](weights_shape)
			merged:       vtl.zeros[T](shape)
		}
	}
	x := swiglu_contiguous_2d[T](input, rows, embed_dim)
	wq := swiglu_contiguous_2d[T](w_q, embed_dim, embed_dim)
	wk := swiglu_contiguous_2d[T](w_k, embed_dim, embed_dim)
	wv := swiglu_contiguous_2d[T](w_v, embed_dim, embed_dim)
	wo := swiglu_contiguous_2d[T](w_o, embed_dim, embed_dim)

	mut q := vtl.empty[T](shape, memory: .row_major)
	mut k := vtl.empty[T](shape, memory: .row_major)
	mut v := vtl.empty[T](shape, memory: .row_major)
	attention_matmul[T](.nn, x.data.data, wq.data.data, rows, embed_dim, embed_dim, 1.0, mut
		q.data.data)
	attention_matmul[T](.nn, x.data.data, wk.data.data, rows, embed_dim, embed_dim, 1.0, mut
		k.data.data)
	attention_matmul[T](.nn, x.data.data, wv.data.data, rows, embed_dim, embed_dim, 1.0, mut
		v.data.data)

	// scores[b, h] = scale * Q_h @ K_h^T, one [seq, seq] block per batch and head.
	block := seq_len * seq_len
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut scores := vtl.empty[T](weights_shape, memory: .row_major)
	mut q_head := []T{len: seq_len * head_dim}
	mut k_head := []T{len: seq_len * head_dim}
	mut v_head := []T{len: seq_len * head_dim}
	mut tile := []T{len: block}
	for b in 0 .. batch {
		for h in 0 .. num_heads {
			attention_head_gather[T](q.data.data, b * seq_len, seq_len, embed_dim, h * head_dim,
				head_dim, mut q_head)
			attention_head_gather[T](k.data.data, b * seq_len, seq_len, embed_dim, h * head_dim,
				head_dim, mut k_head)
			attention_matmul[T](.nt, q_head, k_head, seq_len, seq_len, head_dim, scale, mut
				tile)
			off := (b * num_heads + h) * block
			for i in 0 .. block {
				scores.data.data[off + i] = tile[i]
			}
		}
	}
	attn_weights := softmax_forward[T](scores, -1)!

	// merged[b, :, head h] = weights[b, h] @ V_h.
	mut merged := vtl.empty[T](shape, memory: .row_major)
	mut context := []T{len: seq_len * head_dim}
	for b in 0 .. batch {
		for h in 0 .. num_heads {
			attention_head_gather[T](v.data.data, b * seq_len, seq_len, embed_dim, h * head_dim,
				head_dim, mut v_head)
			off := (b * num_heads + h) * block
			weights_block := unsafe { attn_weights.data.data[off..off + block] }
			attention_matmul[T](.nn, weights_block, v_head, seq_len, head_dim, seq_len, 1.0, mut
				context)
			attention_head_scatter[T](context, b * seq_len, seq_len, embed_dim,
				h * head_dim, head_dim, mut merged.data.data)
		}
	}

	mut output := vtl.empty[T](shape, memory: .row_major)
	attention_matmul[T](.nn, merged.data.data, wo.data.data, rows, embed_dim, embed_dim, 1.0, mut
		output.data.data)
	return AttentionForwardCache[T]{
		output:       output
		q:            q
		k:            k
		v:            v
		attn_weights: attn_weights
		merged:       merged
	}
}

// attention_cpu_backward returns `[d_input, d_w_q, d_w_k, d_w_v, d_w_o]` for the upstream
// gradient `grad` of the attention output, using BLAS GEMM.
//
// `q`, `k`, `v`, `attn_weights` and `merged` are the tensors `attention_cpu_forward`
// returned for the same `input` and weights. Inputs may be strided views and are never
// modified. As in the forward pass, a sum that leaves the range of `T` gives the value its
// f64 sum has, and every other sum is the BLAS sum in `T`, with the rounding of `T`.
@[direct_array_access]
pub fn attention_cpu_backward[T](grad &vtl.Tensor[T], input &vtl.Tensor[T], w_q &vtl.Tensor[T], w_k &vtl.Tensor[T], w_v &vtl.Tensor[T], w_o &vtl.Tensor[T], q &vtl.Tensor[T], k &vtl.Tensor[T], v &vtl.Tensor[T], attn_weights &vtl.Tensor[T], merged &vtl.Tensor[T], num_heads int) ![]&vtl.Tensor[T] {
	attention_cpu_check[T](input, w_q, w_k, w_v, w_o, num_heads)!
	batch, seq_len, embed_dim := input.shape[0], input.shape[1], input.shape[2]
	head_dim := embed_dim / num_heads
	rows := batch * seq_len
	shape := [batch, seq_len, embed_dim]
	for cached in [grad, q, k, v, merged] {
		if cached.shape != shape {
			return error('attention backward: expected shape ${shape}, got ${cached.shape}')
		}
	}
	if attn_weights.shape != [batch, num_heads, seq_len, seq_len] {
		return error('attention backward: unexpected attention weights shape ${attn_weights.shape}')
	}
	weight_shape := [embed_dim, embed_dim]
	mut d_input := vtl.zeros[T](shape)
	mut d_w_q := vtl.zeros[T](weight_shape)
	mut d_w_k := vtl.zeros[T](weight_shape)
	mut d_w_v := vtl.zeros[T](weight_shape)
	mut d_w_o := vtl.zeros[T](weight_shape)
	if rows == 0 {
		return [d_input, d_w_q, d_w_k, d_w_v, d_w_o]
	}
	g := swiglu_contiguous_2d[T](grad, rows, embed_dim)
	x := swiglu_contiguous_2d[T](input, rows, embed_dim)
	wq := swiglu_contiguous_2d[T](w_q, embed_dim, embed_dim)
	wk := swiglu_contiguous_2d[T](w_k, embed_dim, embed_dim)
	wv := swiglu_contiguous_2d[T](w_v, embed_dim, embed_dim)
	wo := swiglu_contiguous_2d[T](w_o, embed_dim, embed_dim)
	qc := swiglu_contiguous_2d[T](q, rows, embed_dim)
	kc := swiglu_contiguous_2d[T](k, rows, embed_dim)
	vc := swiglu_contiguous_2d[T](v, rows, embed_dim)
	mc := swiglu_contiguous_2d[T](merged, rows, embed_dim)
	block := seq_len * seq_len
	ac := swiglu_contiguous_2d[T](attn_weights, batch * num_heads, block)

	// Output projection: output = merged @ W_o.
	attention_matmul[T](.tn, mc.data.data, g.data.data, embed_dim, embed_dim, rows, 1.0, mut
		d_w_o.data.data)
	mut d_merged := []T{len: rows * embed_dim}
	attention_matmul[T](.nt, g.data.data, wo.data.data, rows, embed_dim, embed_dim, 1.0, mut
		d_merged)

	// Per batch and head: context = A @ V_h, A = softmax(scale * Q_h @ K_h^T).
	scale := 1.0 / math.sqrt(f64(head_dim))
	mut d_q := []T{len: rows * embed_dim}
	mut d_k := []T{len: rows * embed_dim}
	mut d_v := []T{len: rows * embed_dim}
	head_len := seq_len * head_dim
	mut d_context := []T{len: head_len}
	mut q_head := []T{len: head_len}
	mut k_head := []T{len: head_len}
	mut v_head := []T{len: head_len}
	mut d_head := []T{len: head_len}
	mut d_scores := []T{len: block}
	mut d_a := []f64{len: seq_len}
	for b in 0 .. batch {
		row_start := b * seq_len
		for h in 0 .. num_heads {
			col_start := h * head_dim
			attention_head_gather[T](d_merged, row_start, seq_len, embed_dim, col_start,
				head_dim, mut d_context)
			attention_head_gather[T](qc.data.data, row_start, seq_len, embed_dim, col_start,
				head_dim, mut q_head)
			attention_head_gather[T](kc.data.data, row_start, seq_len, embed_dim, col_start,
				head_dim, mut k_head)
			attention_head_gather[T](vc.data.data, row_start, seq_len, embed_dim, col_start,
				head_dim, mut v_head)
			off := (b * num_heads + h) * block
			a := unsafe { ac.data.data[off..off + block] }

			// d_V_h = A^T @ d_context.
			attention_matmul[T](.tn, a, d_context, seq_len, head_dim, seq_len, 1.0, mut d_head)
			attention_head_scatter[T](d_head, row_start, seq_len, embed_dim, col_start,
				head_dim, mut d_v)

			// d_A = d_context @ V_h^T, then through the row-wise softmax. A row that ends up
			// with a NaN or an infinity, from d_A or from the sums below, is computed again in
			// f64 from d_context and V_h, so this product needs no check of its own.
			matmul_nt_blas[T](d_context, v_head, seq_len, seq_len, head_dim, mut d_scores)
			for i in 0 .. seq_len {
				row := i * seq_len
				mut softmax_dot := vtl.cast[T](0.0)
				for j in 0 .. seq_len {
					softmax_dot += d_scores[row + j] * a[row + j]
				}
				for j in 0 .. seq_len {
					d_scores[row + j] = a[row + j] * (d_scores[row + j] - softmax_dot)
				}
				for j in 0 .. seq_len {
					if attention_not_finite[T](d_scores[row + j]) {
						attention_softmax_row_f64[T](d_context, v_head, a, i, seq_len, head_dim, mut
							d_a, mut d_scores)
						break
					}
				}
			}

			// d_Q_h = scale * d_scores @ K_h; d_K_h = scale * d_scores^T @ Q_h.
			attention_matmul[T](.nn, d_scores, k_head, seq_len, head_dim, seq_len, scale, mut
				d_head)
			attention_head_scatter[T](d_head, row_start, seq_len, embed_dim, col_start,
				head_dim, mut d_q)
			attention_matmul[T](.tn, d_scores, q_head, seq_len, head_dim, seq_len, scale, mut
				d_head)
			attention_head_scatter[T](d_head, row_start, seq_len, embed_dim, col_start,
				head_dim, mut d_k)
		}
	}

	// Q/K/V projections: q = x @ W_q, and likewise for k and v.
	attention_matmul[T](.tn, x.data.data, d_q, embed_dim, embed_dim, rows, 1.0, mut d_w_q.data.data)
	attention_matmul[T](.tn, x.data.data, d_k, embed_dim, embed_dim, rows, 1.0, mut d_w_k.data.data)
	attention_matmul[T](.tn, x.data.data, d_v, embed_dim, embed_dim, rows, 1.0, mut d_w_v.data.data)
	// d_input adds three products. Each may be out of range by itself while the sum is not,
	// so the check is on the sum: an element that is NaN or infinite is one f64 sum of all
	// three, and the products need no check of their own.
	mut part := []T{len: rows * embed_dim}
	matmul_nt_blas[T](d_q, wq.data.data, rows, embed_dim, embed_dim, mut d_input.data.data)
	matmul_nt_blas[T](d_k, wk.data.data, rows, embed_dim, embed_dim, mut part)
	for i in 0 .. rows * embed_dim {
		d_input.data.data[i] += part[i]
	}
	matmul_nt_blas[T](d_v, wv.data.data, rows, embed_dim, embed_dim, mut part)
	for i in 0 .. rows * embed_dim {
		d_input.data.data[i] += part[i]
	}
	for r in 0 .. rows {
		for i in 0 .. embed_dim {
			if attention_not_finite[T](d_input.data.data[r * embed_dim + i]) {
				mut sum := f64(0)
				for o in 0 .. embed_dim {
					sum += f64(d_q[r * embed_dim + o]) * f64(wq.data.data[i * embed_dim + o])
					sum += f64(d_k[r * embed_dim + o]) * f64(wk.data.data[i * embed_dim + o])
					sum += f64(d_v[r * embed_dim + o]) * f64(wv.data.data[i * embed_dim + o])
				}
				d_input.data.data[r * embed_dim + i] = vtl.cast[T](sum)
			}
		}
	}
	return [d_input, d_w_q, d_w_k, d_w_v, d_w_o]
}
