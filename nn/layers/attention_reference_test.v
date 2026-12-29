module layers

import math
import vtl
import vtl.autograd
import vtl.nn.internal

// Element-by-element reference for multi-head attention. It is the formulation the layer
// used before its GEMM-backed kernel, kept here so the kernel is checked against it.
struct AttentionReference[T] {
	q       &vtl.Tensor[T] = unsafe { nil }
	k       &vtl.Tensor[T] = unsafe { nil }
	v       &vtl.Tensor[T] = unsafe { nil }
	weights &vtl.Tensor[T] = unsafe { nil }
	merged  &vtl.Tensor[T] = unsafe { nil }
	output  &vtl.Tensor[T] = unsafe { nil }
}

fn reference_project[T](input &vtl.Tensor[T], weight &vtl.Tensor[T]) &vtl.Tensor[T] {
	batch, seq_len, embed_dim := input.shape[0], input.shape[1], input.shape[2]
	mut output := vtl.zeros[T]([batch, seq_len, embed_dim])
	for b in 0 .. batch {
		for s in 0 .. seq_len {
			for out_dim in 0 .. embed_dim {
				mut sum := f64(0)
				for in_dim in 0 .. embed_dim {
					sum += f64(input.get([b, s, in_dim])) * f64(weight.get([in_dim, out_dim]))
				}
				output.set([b, s, out_dim], vtl.cast[T](sum))
			}
		}
	}
	return output
}

fn reference_forward[T](input &vtl.Tensor[T], w_q &vtl.Tensor[T], w_k &vtl.Tensor[T], w_v &vtl.Tensor[T], w_o &vtl.Tensor[T], num_heads int) !AttentionReference[T] {
	batch, seq_len, embed_dim := input.shape[0], input.shape[1], input.shape[2]
	head_dim := embed_dim / num_heads
	q := reference_project[T](input, w_q)
	k := reference_project[T](input, w_k)
	v := reference_project[T](input, w_v)
	mut scores := vtl.zeros[T]([batch, num_heads, seq_len, seq_len])
	scale := 1.0 / math.sqrt(f64(head_dim))
	for b in 0 .. batch {
		for h in 0 .. num_heads {
			for i in 0 .. seq_len {
				for j in 0 .. seq_len {
					mut dot := f64(0)
					for d in 0 .. head_dim {
						feature := h * head_dim + d
						dot += f64(q.get([b, i, feature])) * f64(k.get([b, j, feature]))
					}
					scores.set([b, h, i, j], vtl.cast[T](dot * scale))
				}
			}
		}
	}
	weights := internal.softmax_forward[T](scores, -1)!
	mut merged := vtl.zeros[T]([batch, seq_len, embed_dim])
	for b in 0 .. batch {
		for i in 0 .. seq_len {
			for h in 0 .. num_heads {
				for d in 0 .. head_dim {
					feature := h * head_dim + d
					mut sum := f64(0)
					for j in 0 .. seq_len {
						sum += f64(weights.get([b, h, i, j])) * f64(v.get([b, j, feature]))
					}
					merged.set([b, i, feature], vtl.cast[T](sum))
				}
			}
		}
	}
	return AttentionReference[T]{
		q:       q
		k:       k
		v:       v
		weights: weights
		merged:  merged
		output:  reference_project[T](merged, w_o)
	}
}

// reference_backward returns [d_input, d_w_q, d_w_k, d_w_v, d_w_o] for upstream `grad`.
fn reference_backward[T](grad &vtl.Tensor[T], input &vtl.Tensor[T], w_q &vtl.Tensor[T], w_k &vtl.Tensor[T], w_v &vtl.Tensor[T], w_o &vtl.Tensor[T], ref AttentionReference[T], num_heads int) []&vtl.Tensor[T] {
	batch, seq_len, embed_dim := input.shape[0], input.shape[1], input.shape[2]
	head_dim := embed_dim / num_heads
	mut d_input := vtl.zeros[T](input.shape)
	mut d_w_q := vtl.zeros[T](w_q.shape)
	mut d_w_k := vtl.zeros[T](w_k.shape)
	mut d_w_v := vtl.zeros[T](w_v.shape)
	mut d_w_o := vtl.zeros[T](w_o.shape)
	mut d_q := vtl.zeros[T](input.shape)
	mut d_k := vtl.zeros[T](input.shape)
	mut d_v := vtl.zeros[T](input.shape)
	mut d_merged := vtl.zeros[T](input.shape)
	mut d_scores := vtl.zeros[T](ref.weights.shape)
	for b in 0 .. batch {
		for s in 0 .. seq_len {
			for i in 0 .. embed_dim {
				mut sum := f64(0)
				for o in 0 .. embed_dim {
					dout := f64(grad.get([b, s, o]))
					sum += dout * f64(w_o.get([i, o]))
					d_w_o.set([i, o], vtl.cast[T](f64(d_w_o.get([i, o])) +
						f64(ref.merged.get([b, s, i])) * dout))
				}
				d_merged.set([b, s, i], vtl.cast[T](sum))
			}
		}
	}
	scale := 1.0 / math.sqrt(f64(head_dim))
	for b in 0 .. batch {
		for h in 0 .. num_heads {
			for i in 0 .. seq_len {
				mut softmax_dot := f64(0)
				mut d_weights := []f64{len: seq_len}
				for j in 0 .. seq_len {
					mut d_weight := f64(0)
					for d in 0 .. head_dim {
						feature := h * head_dim + d
						d_context := f64(d_merged.get([b, i, feature]))
						d_weight += d_context * f64(ref.v.get([b, j, feature]))
						d_v.set([b, j, feature], vtl.cast[T](f64(d_v.get([b, j, feature])) +
							f64(ref.weights.get([b, h, i, j])) * d_context))
					}
					d_weights[j] = d_weight
					softmax_dot += d_weight * f64(ref.weights.get([b, h, i, j]))
				}
				for j in 0 .. seq_len {
					a := f64(ref.weights.get([b, h, i, j]))
					d_scores.set([b, h, i, j], vtl.cast[T](a * (d_weights[j] - softmax_dot)))
				}
			}
			for i in 0 .. seq_len {
				for d in 0 .. head_dim {
					feature := h * head_dim + d
					mut q_grad := f64(0)
					mut k_grad := f64(0)
					for j in 0 .. seq_len {
						q_grad += f64(d_scores.get([b, h, i, j])) * f64(ref.k.get([b, j, feature]))
						k_grad += f64(d_scores.get([b, h, j, i])) * f64(ref.q.get([b, j, feature]))
					}
					d_q.set([b, i, feature], vtl.cast[T](q_grad * scale))
					d_k.set([b, i, feature], vtl.cast[T](k_grad * scale))
				}
			}
		}
	}
	for b in 0 .. batch {
		for s in 0 .. seq_len {
			for i in 0 .. embed_dim {
				mut input_grad := f64(0)
				x := f64(input.get([b, s, i]))
				for o in 0 .. embed_dim {
					dq := f64(d_q.get([b, s, o]))
					dk := f64(d_k.get([b, s, o]))
					dv := f64(d_v.get([b, s, o]))
					d_w_q.set([i, o], vtl.cast[T](f64(d_w_q.get([i, o])) + x * dq))
					d_w_k.set([i, o], vtl.cast[T](f64(d_w_k.get([i, o])) + x * dk))
					d_w_v.set([i, o], vtl.cast[T](f64(d_w_v.get([i, o])) + x * dv))
					input_grad += dq * f64(w_q.get([i, o])) + dk * f64(w_k.get([i, o])) +
						dv * f64(w_v.get([i, o]))
				}
				d_input.set([b, s, i], vtl.cast[T](input_grad))
			}
		}
	}
	return [d_input, d_w_q, d_w_k, d_w_v, d_w_o]
}

// attention_fixture fills a tensor with distinct, sign-changing values derived from `seed`.
fn attention_fixture[T](shape []int, seed f64) !&vtl.Tensor[T] {
	mut size := 1
	for dim in shape {
		size *= dim
	}
	mut values := []T{len: size}
	for i in 0 .. size {
		values[i] = vtl.cast[T](0.6 * math.sin(seed + 0.37 * f64(i)) + 0.05 * f64(i % 3))
	}
	return vtl.from_array(values, shape)
}

// attention_sequence_first builds a `[batch, seq, embed]` tensor that is a strided view
// of `[seq, batch, embed]` storage, so raw-memory order differs from logical order.
fn attention_sequence_first[T](batch int, seq_len int, embed_dim int, seed f64) !&vtl.Tensor[T] {
	base := attention_fixture[T]([seq_len, batch, embed_dim], seed)!
	return base.swapaxes(0, 1)
}

fn assert_attention_close[T](label string, got &vtl.Tensor[T], want &vtl.Tensor[T], tolerance f64) {
	assert got.shape == want.shape, '${label}: shape ${got.shape} != ${want.shape}'
	got_values := got.to_array()
	want_values := want.to_array()
	for i in 0 .. want_values.len {
		diff := math.abs(f64(got_values[i]) - f64(want_values[i]))
		limit := tolerance * (1.0 + math.abs(f64(want_values[i])))
		assert diff <= limit, '${label}[${i}]: got ${got_values[i]}, want ${want_values[i]}'
	}
}

// check_attention_kernel compares the GEMM kernel with the reference for one cell.
fn check_attention_kernel[T](batch int, seq_len int, embed_dim int, num_heads int, strided bool, tolerance f64) ! {
	label := 'b${batch} s${seq_len} e${embed_dim} h${num_heads} strided=${strided}'
	input := if strided {
		attention_sequence_first[T](batch, seq_len, embed_dim, 0.1)!
	} else {
		attention_fixture[T]([batch, seq_len, embed_dim], 0.1)!
	}
	grad := if strided {
		attention_sequence_first[T](batch, seq_len, embed_dim, 5.3)!
	} else {
		attention_fixture[T]([batch, seq_len, embed_dim], 5.3)!
	}
	assert input.is_row_major_contiguous() != strided, '${label}: fixture layout'
	w_q := attention_fixture[T]([embed_dim, embed_dim], 1.2)!
	w_k := attention_fixture[T]([embed_dim, embed_dim], 2.4)!
	w_v := attention_fixture[T]([embed_dim, embed_dim], 3.6)!
	w_o := attention_fixture[T]([embed_dim, embed_dim], 4.8)!

	want := reference_forward[T](input, w_q, w_k, w_v, w_o, num_heads)!
	got := internal.attention_cpu_forward[T](input, w_q, w_k, w_v, w_o, num_heads)!
	assert_attention_close[T]('${label} q', got.q, want.q, tolerance)
	assert_attention_close[T]('${label} k', got.k, want.k, tolerance)
	assert_attention_close[T]('${label} v', got.v, want.v, tolerance)
	assert_attention_close[T]('${label} weights', got.attn_weights, want.weights, tolerance)
	assert_attention_close[T]('${label} merged', got.merged, want.merged, tolerance)
	assert_attention_close[T]('${label} output', got.output, want.output, tolerance)

	want_grads := reference_backward[T](grad, input, w_q, w_k, w_v, w_o, want, num_heads)
	got_grads := internal.attention_cpu_backward[T](grad, input, w_q, w_k, w_v, w_o, got.q,
		got.k, got.v, got.attn_weights, got.merged, num_heads)!
	names := ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o']
	assert got_grads.len == names.len
	for i, name in names {
		assert_attention_close[T]('${label} ${name}', got_grads[i], want_grads[i], tolerance)
	}
}

fn test_attention_kernel_matches_reference_f64_single_head() ! {
	check_attention_kernel[f64](1, 3, 4, 1, false, 1e-12)!
	check_attention_kernel[f64](2, 3, 4, 1, false, 1e-12)!
}

fn test_attention_kernel_matches_reference_f64_multi_head() ! {
	check_attention_kernel[f64](1, 5, 6, 3, false, 1e-12)!
	check_attention_kernel[f64](2, 5, 6, 3, false, 1e-12)!
}

fn test_attention_kernel_matches_reference_f32_single_head() ! {
	check_attention_kernel[f32](1, 3, 4, 1, false, 1e-4)!
	check_attention_kernel[f32](2, 3, 4, 1, false, 1e-4)!
}

fn test_attention_kernel_matches_reference_f32_multi_head() ! {
	check_attention_kernel[f32](1, 5, 6, 3, false, 1e-4)!
	check_attention_kernel[f32](2, 5, 6, 3, false, 1e-4)!
}

fn test_attention_kernel_matches_reference_on_strided_input() ! {
	check_attention_kernel[f64](2, 5, 6, 3, true, 1e-12)!
	check_attention_kernel[f32](2, 5, 6, 3, true, 1e-4)!
}

// check_attention_integer compares the kernel with the reference for an integer element type,
// exactly. The weights are the identity and each token's score with itself is far above its
// score with the other token, so the output is the input.
fn check_attention_integer[T](values []T, seq_len int, embed_dim int, num_heads int) ! {
	label := 'integer s${seq_len} e${embed_dim} h${num_heads}'
	mut identity := []T{len: embed_dim * embed_dim}
	for i in 0 .. embed_dim {
		identity[i * embed_dim + i] = T(1)
	}
	mut grad_values := []T{len: values.len}
	for i in 0 .. grad_values.len {
		grad_values[i] = T(i + 1)
	}
	shape := [1, seq_len, embed_dim]
	input := vtl.from_array(values, shape)!
	grad := vtl.from_array(grad_values, shape)!
	w := vtl.from_array(identity, [embed_dim, embed_dim])!

	want := reference_forward[T](input, w, w, w, w, num_heads)!
	assert want.output.to_array() == values, '${label}: the reference output is not the input'
	got := internal.attention_cpu_forward[T](input, w, w, w, w, num_heads)!
	assert got.attn_weights.to_array() == want.weights.to_array(), '${label} weights: got ${got.attn_weights.to_array()}'
	assert got.output.to_array() == values, '${label} output: got ${got.output.to_array()}'

	want_grads := reference_backward[T](grad, input, w, w, w, w, want, num_heads)
	got_grads := internal.attention_cpu_backward[T](grad, input, w, w, w, w, got.q, got.k,
		got.v, got.attn_weights, got.merged, num_heads)!
	names := ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o']
	assert got_grads.len == names.len
	mut nonzero := 0
	for i, name in names {
		assert got_grads[i].to_array() == want_grads[i].to_array(), '${label} ${name}: got ${got_grads[i].to_array()}, want ${want_grads[i].to_array()}'
		nonzero += want_grads[i].to_array().filter(it != T(0)).len
	}
	assert nonzero > 0, '${label}: every reference gradient is zero'
}

// With an integer element type the score scale 1 / sqrt(head_dim) is below 1 as soon as a
// head has two features; cast to the type by itself it is 0.
fn test_attention_kernel_matches_reference_for_integer_types() ! {
	check_attention_integer[int]([10, 0, 0, 20], 2, 2, 1)!
	check_attention_integer[i64]([i64(10), 0, 0, 20], 2, 2, 1)!
	check_attention_integer[int]([10, 0, 0, 30, 0, 20, 40, 0], 2, 4, 2)!
}

// A token's product with itself is outside the element type's range here, 256 for u8 and 2.5e9
// for i32, while its score, the product times 1 / sqrt(2), fits.
fn test_attention_kernel_matches_reference_when_an_integer_sum_leaves_the_type() ! {
	check_attention_integer[u8]([u8(16), 0, 0, 16], 2, 2, 1)!
	check_attention_integer[i32]([i32(50000), 0, 0, 50000], 2, 2, 1)!
}

// check_attention_layer_backprop runs the layer and backprop with `requires` saying which of
// input, w_q, w_k, w_v and w_o take a gradient, and compares each of those gradients with the
// reference. The layer must hand the kernel's five gradients to the right variables.
fn check_attention_layer_backprop[T](requires []bool, tolerance f64) ! {
	batch, seq_len, embed_dim, num_heads := 2, 5, 6, 3
	label := 'layer requires=${requires}'
	ctx := autograd.ctx[T]()
	input := ctx.variable(attention_fixture[T]([batch, seq_len, embed_dim], 0.1)!,
		requires_grad: requires[0]
	)
	w_q := ctx.variable(attention_fixture[T]([embed_dim, embed_dim], 1.2)!,
		requires_grad: requires[1]
	)
	w_k := ctx.variable(attention_fixture[T]([embed_dim, embed_dim], 2.4)!,
		requires_grad: requires[2]
	)
	w_v := ctx.variable(attention_fixture[T]([embed_dim, embed_dim], 3.6)!,
		requires_grad: requires[3]
	)
	w_o := ctx.variable(attention_fixture[T]([embed_dim, embed_dim], 4.8)!,
		requires_grad: requires[4]
	)
	layer := &MultiHeadAttentionLayer[T]{
		embed_dim: embed_dim
		num_heads: num_heads
		head_dim:  embed_dim / num_heads
		w_q:       w_q
		w_k:       w_k
		w_v:       w_v
		w_o:       w_o
	}
	mut result := layer.forward(input)!
	want := reference_forward[T](input.value, w_q.value, w_k.value, w_v.value, w_o.value,
		num_heads)!
	assert_attention_close[T]('${label} output', result.value, want.output, tolerance)

	result.backprop()!
	ones := vtl.ones[T]([batch, seq_len, embed_dim])
	want_grads := reference_backward[T](ones, input.value, w_q.value, w_k.value, w_v.value,
		w_o.value, want, num_heads)
	variables := [input, w_q, w_k, w_v, w_o]
	for i, name in ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o'] {
		if requires[i] {
			assert_attention_close[T]('${label} ${name}', variables[i].grad, want_grads[i],
				tolerance)
		}
	}
}

fn test_attention_layer_backprop_matches_reference() ! {
	check_attention_layer_backprop[f64]([true, true, true, true, true], 1e-12)!
}

fn test_attention_layer_backprop_matches_reference_f32() ! {
	check_attention_layer_backprop[f32]([true, true, true, true, true], 1e-4)!
}

// Each variable alone must still get its gradient: the layer records the operation when any
// one of the five takes a gradient.
fn test_attention_layer_backprop_with_one_variable_requiring_grad() ! {
	for only in 0 .. 5 {
		mut requires := []bool{len: 5}
		requires[only] = true
		check_attention_layer_backprop[f64](requires, 1e-12)!
	}
}

// attention_strided_copy returns a tensor with the values of `t` whose storage has the first
// two axes swapped, so raw-memory order differs from logical order.
fn attention_strided_copy[T](t &vtl.Tensor[T]) !&vtl.Tensor[T] {
	swapped := t.swapaxes(0, 1)!
	return swapped.copy(.row_major).swapaxes(0, 1)
}

// check_attention_strided_weights passes all four projection weights as strided views.
fn check_attention_strided_weights[T](tolerance f64) ! {
	batch, seq_len, embed_dim, num_heads := 2, 5, 6, 3
	input := attention_fixture[T]([batch, seq_len, embed_dim], 0.1)!
	grad := attention_fixture[T]([batch, seq_len, embed_dim], 5.3)!
	w_q := attention_strided_copy[T](attention_fixture[T]([embed_dim, embed_dim], 1.2)!)!
	w_k := attention_strided_copy[T](attention_fixture[T]([embed_dim, embed_dim], 2.4)!)!
	w_v := attention_strided_copy[T](attention_fixture[T]([embed_dim, embed_dim], 3.6)!)!
	w_o := attention_strided_copy[T](attention_fixture[T]([embed_dim, embed_dim], 4.8)!)!
	for weight in [w_q, w_k, w_v, w_o] {
		assert !weight.is_row_major_contiguous(), 'strided weights: fixture layout'
	}
	want := reference_forward[T](input, w_q, w_k, w_v, w_o, num_heads)!
	got := internal.attention_cpu_forward[T](input, w_q, w_k, w_v, w_o, num_heads)!
	assert_attention_close[T]('strided weights: weights', got.attn_weights, want.weights,
		tolerance)
	assert_attention_close[T]('strided weights: output', got.output, want.output, tolerance)
	want_grads := reference_backward[T](grad, input, w_q, w_k, w_v, w_o, want, num_heads)
	got_grads := internal.attention_cpu_backward[T](grad, input, w_q, w_k, w_v, w_o, got.q,
		got.k, got.v, got.attn_weights, got.merged, num_heads)!
	for i, name in ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o'] {
		assert_attention_close[T]('strided weights: ${name}', got_grads[i], want_grads[i],
			tolerance)
	}
}

fn test_attention_kernel_matches_reference_on_strided_weights() ! {
	check_attention_strided_weights[f64](1e-12)!
	check_attention_strided_weights[f32](1e-4)!
}

// The backward kernel takes the forward tensors from its caller, so each of them may be a
// strided view. One tensor at a time is replaced by a strided copy of itself.
fn test_attention_backward_matches_reference_on_strided_forward_tensors() ! {
	batch, seq_len, embed_dim, num_heads := 2, 5, 6, 3
	input := attention_fixture[f64]([batch, seq_len, embed_dim], 0.1)!
	grad := attention_fixture[f64]([batch, seq_len, embed_dim], 5.3)!
	w_q := attention_fixture[f64]([embed_dim, embed_dim], 1.2)!
	w_k := attention_fixture[f64]([embed_dim, embed_dim], 2.4)!
	w_v := attention_fixture[f64]([embed_dim, embed_dim], 3.6)!
	w_o := attention_fixture[f64]([embed_dim, embed_dim], 4.8)!
	want := reference_forward[f64](input, w_q, w_k, w_v, w_o, num_heads)!
	want_grads := reference_backward[f64](grad, input, w_q, w_k, w_v, w_o, want, num_heads)
	cache := internal.attention_cpu_forward[f64](input, w_q, w_k, w_v, w_o, num_heads)!
	for strided, tensor_name in ['q', 'k', 'v', 'attn_weights', 'merged'] {
		mut tensors := [cache.q, cache.k, cache.v, cache.attn_weights, cache.merged]
		tensors[strided] = attention_strided_copy[f64](tensors[strided])!
		assert !tensors[strided].is_row_major_contiguous(), 'strided ${tensor_name}: fixture layout'
		got_grads := internal.attention_cpu_backward[f64](grad, input, w_q, w_k, w_v,
			w_o, tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], num_heads)!
		for i, name in ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o'] {
			assert_attention_close[f64]('strided ${tensor_name}: ${name}', got_grads[i],
				want_grads[i], 1e-12)
		}
	}
}

// check_attention_overflow_cell runs one single-head f32 cell whose Q.K products exceed the
// f32 range and compares the kernel with the reference, which sums each score in f64.
// `w_k_values` is the whole `[embed, embed]` key matrix; the other weights are the identity.
fn check_attention_overflow_cell(label string, values []f32, embed_dim int, w_k_values []f32, want_weights []f32) ! {
	seq_len := values.len / embed_dim
	input := vtl.from_array(values, [1, seq_len, embed_dim])!
	mut identity := []f32{len: embed_dim * embed_dim}
	for i in 0 .. embed_dim {
		identity[i * embed_dim + i] = 1.0
	}
	weight := vtl.from_array(identity, [embed_dim, embed_dim])!
	w_k := vtl.from_array(w_k_values, [embed_dim, embed_dim])!

	want := reference_forward[f32](input, weight, w_k, weight, weight, 1)!
	got := internal.attention_cpu_forward[f32](input, weight, w_k, weight, weight, 1)!
	assert want.weights.to_array() == want_weights, '${label}: reference weights'
	assert got.attn_weights.to_array() == want_weights, '${label}: kernel weights'
	assert_attention_close[f32]('${label} output', got.output, want.output, 1e-4)

	grad := vtl.ones[f32]([1, seq_len, embed_dim])
	want_grads := reference_backward[f32](grad, input, weight, w_k, weight, weight, want,
		1)
	got_grads := internal.attention_cpu_backward[f32](grad, input, weight, w_k, weight,
		weight, got.q, got.k, got.v, got.attn_weights, got.merged, 1)!
	for i, name in ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o'] {
		assert_attention_close[f32]('${label} ${name}', got_grads[i], want_grads[i], 1e-4)
	}
}

// Products of opposite sign overflow to +inf and -inf in f32 and add up to NaN; their f64
// sum is -3e40, a score of -inf and a weight of 0.
fn test_attention_kernel_f32_score_of_opposite_overflowing_products() ! {
	values := [f32(1e20), 2e20, 0.1, 0.2]
	w_k := [f32(1.0), 0.0, 0.0, -1.0]
	check_attention_overflow_cell('opposite', values, 2, w_k, [f32(0.0), 1.0, 0.0, 1.0])!
}

// Two products of 2.89e38 add up to +inf in f32, but the scaled score, 2.89e38, fits.
fn test_attention_kernel_f32_score_that_fits_after_scaling() ! {
	values := [f32(1.7e19), 1.7e19, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4]
	mut w_k := []f32{len: 16}
	for i in 0 .. 4 {
		w_k[i * 4 + i] = 1.0
	}
	check_attention_overflow_cell('scaled', values, 4, w_k, [f32(1.0), 0.0, 1.0, 0.0])!
}

// With a negated key matrix every product sum is -inf in f32, and every scaled score fits:
// -2.89e38, -3.06e38 and -3.24e38. A row left at [-inf, -inf] would have NaN weights.
fn test_attention_kernel_f32_negative_score_that_fits_after_scaling() ! {
	values := [f32(1.7e19), 1.7e19, 0.0, 0.0, 1.8e19, 1.8e19, 0.0, 0.0]
	mut w_k := []f32{len: 16}
	for i in 0 .. 4 {
		w_k[i * 4 + i] = -1.0
	}
	check_attention_overflow_cell('negative', values, 4, w_k, [f32(1.0), 0.0, 1.0, 0.0])!
}

// Score (2, 1) is -1e40 + 1e40, NaN in f32 and exactly 0 in f64, while score (1, 2) is
// -2e40: a kernel that sums the wrong pair of rows again gives row 2 the weights [1, 0, 0].
fn test_attention_kernel_f32_overflowing_score_uses_its_own_rows() ! {
	values := [f32(0.1), 0.2, 1e20, 0.0, 1e20, 1e20]
	w_k := [f32(-1.0), 1.0, -1.0, -1.0]
	check_attention_overflow_cell('rows', values, 2, w_k, [f32(0.0), 1.0, 0.0, 1.0, 0.0, 0.0, 0.0,
		1.0, 0.0])!
}

// check_attention_forward_overflow runs one single-head f32 cell with two features, given as
// flat row-major values, and compares the forward tensors with the reference. Each caller
// makes one matrix product of the forward pass add +inf and -inf in f32.
fn check_attention_forward_overflow(label string, values []f32, w_q []f32, w_k []f32, w_v []f32, w_o []f32) ! {
	input := vtl.from_array(values, [1, values.len / 2, 2])!
	wq := vtl.from_array(w_q, [2, 2])!
	wk := vtl.from_array(w_k, [2, 2])!
	wv := vtl.from_array(w_v, [2, 2])!
	wo := vtl.from_array(w_o, [2, 2])!
	want := reference_forward[f32](input, wq, wk, wv, wo, 1)!
	for value in want.output.to_array() {
		assert !math.is_nan(f64(value)), '${label}: the reference output has a NaN'
	}
	got := internal.attention_cpu_forward[f32](input, wq, wk, wv, wo, 1)!
	assert_attention_close[f32]('${label} q', got.q, want.q, 1e-4)
	assert_attention_close[f32]('${label} k', got.k, want.k, 1e-4)
	assert_attention_close[f32]('${label} v', got.v, want.v, 1e-4)
	assert got.attn_weights.to_array() == want.weights.to_array(), '${label}: weights'
	assert_attention_close[f32]('${label} merged', got.merged, want.merged, 1e-4)
	assert_attention_close[f32]('${label} output', got.output, want.output, 1e-4)
}

const attention_identity_2 = [f32(1.0), 0.0, 0.0, 1.0]
const attention_zero_2 = [f32(0.0), 0.0, 0.0, 0.0]
// The first output feature is 1e20 * x0 - 1e20 * x1: for x = [1e20, 1e20] the two products
// are 1e40 and -1e40.
const attention_cancelling_2 = [f32(1e20), 0.0, -1e20, 0.0]

fn test_attention_forward_f32_overflow_in_the_query_projection() ! {
	check_attention_forward_overflow('q projection', [f32(1e20), 1e20, 0.1, 0.2], attention_cancelling_2,
		attention_identity_2, attention_identity_2, attention_identity_2)!
}

fn test_attention_forward_f32_overflow_in_the_key_projection() ! {
	check_attention_forward_overflow('k projection', [f32(1e20), 1e20, 0.1, 0.2], attention_identity_2,
		attention_cancelling_2, attention_identity_2, attention_identity_2)!
}

fn test_attention_forward_f32_overflow_in_the_value_projection() ! {
	check_attention_forward_overflow('v projection', [f32(1e20), 1e20, 0.1, 0.2], attention_zero_2,
		attention_identity_2, attention_cancelling_2, attention_identity_2)!
}

// Two equal tokens and uniform weights make `merged` exactly [1e20, 1e20] in both rows.
fn test_attention_forward_f32_overflow_in_the_output_projection() ! {
	check_attention_forward_overflow('output projection', [f32(1e20), 1e20, 1e20, 1e20],
		attention_zero_2, attention_identity_2, attention_identity_2, attention_cancelling_2)!
}

// AttentionBackwardCell holds hand-built f32 tensors for one direct call of the backward
// kernel: one batch, one head, two features. Everything starts at zero, except that the
// attention weights start as the identity. Indices are flat and row-major: tensor[r, i] is
// r * 2 + i, weight[i, o] is i * 2 + o and weights[i, j] is i * seq + j.
struct AttentionBackwardCell {
	seq int
mut:
	grad    []f32
	x       []f32
	w_q     []f32 = []f32{len: 4}
	w_k     []f32 = []f32{len: 4}
	w_v     []f32 = []f32{len: 4}
	w_o     []f32 = []f32{len: 4}
	q       []f32
	k       []f32
	v       []f32
	weights []f32
	merged  []f32
}

fn attention_backward_cell(seq int) AttentionBackwardCell {
	mut weights := []f32{len: seq * seq}
	for i in 0 .. seq {
		weights[i * seq + i] = 1.0
	}
	return AttentionBackwardCell{
		seq:     seq
		grad:    []f32{len: seq * 2}
		x:       []f32{len: seq * 2}
		q:       []f32{len: seq * 2}
		k:       []f32{len: seq * 2}
		v:       []f32{len: seq * 2}
		weights: weights
		merged:  []f32{len: seq * 2}
	}
}

// set_weight_row replaces row `i` of the attention weights.
fn (mut c AttentionBackwardCell) set_weight_row(i int, row []f32) {
	for j in 0 .. c.seq {
		c.weights[i * c.seq + j] = row[j]
	}
}

// run calls the backward kernel and returns [d_input, d_w_q, d_w_k, d_w_v, d_w_o] as flat
// arrays, after checking that none of them holds a NaN.
fn (c AttentionBackwardCell) run(label string) ![][]f32 {
	shape := [1, c.seq, 2]
	wq := vtl.from_array(c.w_q, [2, 2])!
	wk := vtl.from_array(c.w_k, [2, 2])!
	wv := vtl.from_array(c.w_v, [2, 2])!
	wo := vtl.from_array(c.w_o, [2, 2])!
	grads := internal.attention_cpu_backward[f32](vtl.from_array(c.grad, shape)!, vtl.from_array(c.x,
		shape)!, wq, wk, wv, wo, vtl.from_array(c.q, shape)!, vtl.from_array(c.k, shape)!,
		vtl.from_array(c.v, shape)!, vtl.from_array(c.weights, [1, 1, c.seq, c.seq])!,
		vtl.from_array(c.merged, shape)!, 1)!
	names := ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o']
	mut out := [][]f32{}
	for g, name in names {
		values := grads[g].to_array()
		for i, value in values {
			assert !math.is_nan(f64(value)), '${label}: ${name}[${i}] is NaN'
		}
		out << values
	}
	return out
}

// assert_attention_all_zero checks that every gradient of a cell is exactly zero.
fn assert_attention_all_zero(label string, grads [][]f32) {
	for g, name in ['d_input', 'd_w_q', 'd_w_k', 'd_w_v', 'd_w_o'] {
		assert grads[g] == []f32{len: grads[g].len}, '${label}: ${name} = ${grads[g]}'
	}
}

// d_merged = grad @ W_o^T: row 0 is 1e20 * 1e20 - 1e20 * 1e20.
fn test_attention_backward_f32_overflow_in_d_merged() ! {
	mut c := attention_backward_cell(2)
	c.grad[0], c.grad[1] = 1e20, 1e20
	c.w_o[0], c.w_o[1] = 1e20, -1e20
	assert_attention_all_zero('d_merged', c.run('d_merged')!)
}

// d_w_o = merged^T @ grad: element [0, 0] is 1e20 * 1e20 - 1e20 * 1e20.
fn test_attention_backward_f32_overflow_in_d_w_o() ! {
	mut c := attention_backward_cell(2)
	c.merged[0], c.merged[2] = 1e20, 1e20
	c.grad[0], c.grad[2] = 1e20, -1e20
	assert_attention_all_zero('d_w_o', c.run('d_w_o')!)
}

// d_v = weights^T @ d_merged: every row attends to token 0, so d_v[0, 0] adds
// 3e38 + 3e38 - 3e38 - 3e38, which passes +inf on the way to 0.
fn test_attention_backward_f32_overflow_in_d_v() ! {
	mut c := attention_backward_cell(4)
	for i, value in [f32(3e38), 3e38, -3e38, -3e38] {
		c.set_weight_row(i, [f32(1.0), 0.0, 0.0, 0.0])
		c.grad[i * 2] = value
	}
	c.w_o[0] = 1.0
	assert_attention_all_zero('d_v', c.run('d_v')!)
}

// The gradient of the weights, d_merged @ v^T, is [4, 2, 2e40] in row 0, and the weights of
// that row are [0.5, 0.5, 0]. The f32 product has +inf where the weight is 0, and 0 * inf is
// NaN; in f64 the row's score gradient is [0.5, -0.5, 0].
fn test_attention_backward_f32_overflow_in_the_softmax_row() ! {
	mut c := attention_backward_cell(3)
	c.set_weight_row(0, [f32(0.5), 0.5, 0.0])
	c.set_weight_row(1, [f32(1.0), 0.0, 0.0])
	c.set_weight_row(2, [f32(1.0), 0.0, 0.0])
	c.grad[0], c.grad[1] = 1.0, 1e20
	c.w_o[0], c.w_o[3] = 1.0, 1.0
	c.v[0], c.v[2], c.v[5] = 4.0, 2.0, 2e20
	c.k[0] = f32(math.sqrt2)
	c.x[0] = 1.0
	grads := c.run('softmax row')!
	// d_q[0, 0] = scale * 0.5 * sqrt(2) = 0.5, and d_w_q[0, 0] = x[0, 0] * d_q[0, 0].
	assert math.abs(f64(grads[1][0]) - 0.5) < 1e-6, 'softmax row: d_w_q = ${grads[1]}'
	// d_v[0] = 0.5 * d_merged[0] = [0.5, 5e19], and d_w_v[0] = x[0, 0] * d_v[0].
	assert grads[3][0] == 0.5 && grads[3][1] == f32(5e19), 'softmax row: d_w_v = ${grads[3]}'
	assert grads[0] == []f32{len: 6}, 'softmax row: d_input = ${grads[0]}'
}

// attention_score_gradient_cell builds a cell whose score gradient is [1e20, -1e20] in
// row 0, and the negation of that in row 1 when `both_rows` is set (otherwise row 1 is 0).
fn attention_score_gradient_cell(both_rows bool) AttentionBackwardCell {
	mut c := attention_backward_cell(2)
	c.set_weight_row(0, [f32(0.5), 0.5])
	c.set_weight_row(1, if both_rows { [f32(0.5), 0.5] } else { [f32(1.0), 0.0] })
	c.grad[0] = 1.0
	if both_rows {
		c.grad[2] = -1.0
	}
	c.w_o[0] = 1.0
	c.v[0], c.v[2] = 2e20, -2e20
	return c
}

// d_q = scale * score gradient @ k: element [0, 0] is 1e20 * 1e20 - 1e20 * 1e20.
fn test_attention_backward_f32_overflow_in_d_q() ! {
	mut c := attention_score_gradient_cell(false)
	c.k[0], c.k[2] = 1e20, 1e20
	assert_attention_all_zero('d_q', c.run('d_q')!)
}

// d_k = scale * score gradient^T @ q: element [0, 0] is 1e20 * 1e20 - 1e20 * 1e20.
fn test_attention_backward_f32_overflow_in_d_k() ! {
	mut c := attention_score_gradient_cell(true)
	c.q[0], c.q[2] = 1e20, 1e20
	assert_attention_all_zero('d_k', c.run('d_k')!)
}

// d_q is [1e20, 0] in row 0 and [-1e20, 0] in row 1, and d_w_q = x^T @ d_q.
fn test_attention_backward_f32_overflow_in_d_w_q() ! {
	mut c := attention_score_gradient_cell(true)
	c.k[0] = f32(math.sqrt2)
	c.x[0], c.x[2] = 1e20, 1e20
	assert_attention_all_zero('d_w_q', c.run('d_w_q')!)
}

// d_k is [1e20, 0] in row 0 and [-1e20, 0] in row 1, and d_w_k = x^T @ d_k. d_v is 0.5 in
// both rows, so d_w_v[0, 0] is 1e20.
fn test_attention_backward_f32_overflow_in_d_w_k() ! {
	mut c := attention_score_gradient_cell(false)
	c.q[0] = f32(math.sqrt2)
	c.x[0], c.x[2] = 1e20, 1e20
	grads := c.run('d_w_k')!
	assert grads[2] == []f32{len: 4}, 'd_w_k = ${grads[2]}'
	assert grads[3] == [f32(1e20), 0.0, 0.0, 0.0], 'd_w_k: d_w_v = ${grads[3]}'
}

// d_v is [1e20, 0] in row 0 and [-1e20, 0] in row 1, and d_w_v = x^T @ d_v.
fn test_attention_backward_f32_overflow_in_d_w_v() ! {
	mut c := attention_backward_cell(2)
	c.grad[0], c.grad[2] = 1e20, -1e20
	c.w_o[0] = 1.0
	c.x[0], c.x[2] = 1e20, 1e20
	assert_attention_all_zero('d_w_v', c.run('d_w_v')!)
}

// d_input adds d_q @ W_q^T, d_k @ W_k^T and d_v @ W_v^T. Here the third product alone is
// 1e20 * 1e20 - 1e20 * 1e20.
fn test_attention_backward_f32_overflow_inside_one_d_input_product() ! {
	mut c := attention_backward_cell(2)
	c.grad[0], c.grad[1] = 1e20, 1e20
	c.w_o[0], c.w_o[3] = 1.0, 1.0
	c.w_v[0], c.w_v[1] = 1e20, -1e20
	assert_attention_all_zero('d_input product', c.run('d_input product')!)
}

// Here d_q[0, 0] and d_k[0, 0] are both 1e20, W_q[0, 0] is 1e20 and W_k[0, 0] is -1e20: the
// first two products of d_input[0, 0] are +1e40 and -1e40, each out of range by itself, and
// their sum is 0. The third product adds d_v[0, 0] * W_v[0, 0] = 0.5 * 2, so d_input[0, 0] is 1.
// d_input[1, 0] is d_k[1, 0] * W_k[0, 0] = 1e40, a true overflow.
fn test_attention_backward_f32_overflow_across_d_input_products() ! {
	mut c := attention_score_gradient_cell(false)
	c.k[0] = f32(math.sqrt2)
	c.q[0] = f32(math.sqrt2)
	c.w_q[0] = 1e20
	c.w_k[0] = -1e20
	c.w_v[0] = 2.0
	grads := c.run('d_input sum')!
	assert grads[0][0] == 1.0, 'd_input sum: d_input = ${grads[0]}'
	assert math.is_inf(f64(grads[0][2]), 1), 'd_input sum: d_input = ${grads[0]}'
	assert grads[0][1] == 0.0 && grads[0][3] == 0.0, 'd_input sum: d_input = ${grads[0]}'
}

// check_attention_empty runs the kernel on an input with no rows and checks every tensor
// it returns: an empty d_input and four zero weight gradients.
fn check_attention_empty(shape []int) ! {
	input := vtl.zeros[f64](shape)
	weight := vtl.ones[f64]([4, 4])
	got := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2)!
	assert got.output.shape == shape
	assert got.attn_weights.shape == [shape[0], 2, shape[1], shape[1]]
	grads := internal.attention_cpu_backward[f64](input, input, weight, weight, weight, weight,
		got.q, got.k, got.v, got.attn_weights, got.merged, 2)!
	assert grads.len == 5
	assert grads[0].shape == shape
	for i, name in ['d_w_q', 'd_w_k', 'd_w_v', 'd_w_o'] {
		assert grads[i + 1].shape == [4, 4], '${shape} ${name}: shape ${grads[i + 1].shape}'
		assert grads[i + 1].to_array() == []f64{len: 16}, '${shape} ${name}'
	}
}

fn test_attention_kernel_handles_empty_sequence() ! {
	check_attention_empty([2, 0, 4])!
}

fn test_attention_kernel_handles_empty_batch() ! {
	check_attention_empty([0, 3, 4])!
}

fn test_attention_kernel_rejects_indivisible_heads() {
	input := vtl.ones[f64]([1, 2, 4])
	weight := vtl.ones[f64]([4, 4])
	if _ := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 3) {
		assert false, 'attention kernel must reject embed_dim 4 with 3 heads'
	} else {
		assert err.msg().contains('divisible by num_heads'), err.msg()
	}
}

fn test_attention_kernel_rejects_zero_heads() {
	input := vtl.ones[f64]([1, 2, 4])
	weight := vtl.ones[f64]([4, 4])
	if _ := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 0) {
		assert false, 'attention kernel must reject 0 heads'
	} else {
		assert err.msg().contains('divisible by num_heads'), err.msg()
	}
}

fn test_attention_kernel_rejects_zero_embed_dim() {
	input := vtl.zeros[f64]([1, 2, 0])
	weight := vtl.zeros[f64]([0, 0])
	if _ := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2) {
		assert false, 'attention kernel must reject embed_dim 0'
	} else {
		assert err.msg().contains('embed_dim must be positive'), err.msg()
	}
}

fn test_attention_kernel_rejects_rank_2_input() {
	weight := vtl.ones[f64]([4, 4])
	if _ := internal.attention_cpu_forward[f64](weight, weight, weight, weight, weight, 2) {
		assert false, 'attention kernel must reject a rank-2 input'
	} else {
		assert err.msg().contains('input must be [batch, seq_len, embed_dim]'), err.msg()
	}
}

fn test_attention_kernel_rejects_rank_4_input() {
	input := vtl.ones[f64]([1, 2, 4, 4])
	weight := vtl.ones[f64]([4, 4])
	if _ := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2) {
		assert false, 'attention kernel must reject a rank-4 input'
	} else {
		assert err.msg().contains('input must be [batch, seq_len, embed_dim]'), err.msg()
	}
}

fn test_attention_kernel_rejects_mismatched_weight_shape() {
	input := vtl.ones[f64]([1, 2, 4])
	weight := vtl.ones[f64]([4, 4])
	narrow := vtl.ones[f64]([4, 2])
	names := ['w_q', 'w_k', 'w_v', 'w_o']
	for bad, name in names {
		mut weights := [weight, weight, weight, weight]
		weights[bad] = narrow
		if _ := internal.attention_cpu_forward[f64](input, weights[0], weights[1], weights[2],
			weights[3], 2)
		{
			assert false, 'attention kernel must reject a [4, 2] ${name} for embed_dim 4'
		} else {
			assert err.msg().contains('projection weights must be [4, 4], got [4, 2]'), '${name}: ${err.msg()}'
		}
	}
}

// A weight whose second dimension is right and whose first is wrong is rejected too.
fn test_attention_kernel_rejects_weight_with_wrong_row_count() {
	input := vtl.ones[f64]([1, 2, 4])
	weight := vtl.ones[f64]([4, 4])
	tall := vtl.ones[f64]([5, 4])
	names := ['w_q', 'w_k', 'w_v', 'w_o']
	for bad, name in names {
		mut weights := [weight, weight, weight, weight]
		weights[bad] = tall
		if _ := internal.attention_cpu_forward[f64](input, weights[0], weights[1], weights[2],
			weights[3], 2)
		{
			assert false, 'attention kernel must reject a [5, 4] ${name} for embed_dim 4'
		} else {
			assert err.msg().contains('projection weights must be [4, 4], got [5, 4]'), '${name}: ${err.msg()}'
		}
	}
}

// With several wrong weights, the error names the first one in argument order.
fn test_attention_kernel_reports_first_mismatched_weight() {
	input := vtl.ones[f64]([1, 2, 4])
	weight := vtl.ones[f64]([4, 4])
	if _ := internal.attention_cpu_forward[f64](input, weight, vtl.ones[f64]([4, 2]), weight,
		vtl.ones[f64]([4, 3]), 2)
	{
		assert false, 'attention kernel must reject a [4, 2] w_k and a [4, 3] w_o'
	} else {
		assert err.msg().contains('got [4, 2]'), err.msg()
	}
}

// With several wrong tensors, the error names the first one in argument order.
fn test_attention_backward_reports_first_mismatched_tensor() ! {
	input := attention_fixture[f64]([1, 2, 4], 0.1)!
	weight := attention_fixture[f64]([4, 4], 1.2)!
	cache := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2)!
	if _ := internal.attention_cpu_backward[f64](input, input, weight, weight, weight, weight,
		vtl.ones[f64]([1, 3, 4]), cache.k, cache.v, cache.attn_weights, vtl.ones[f64]([
			1,
			5,
			4,
		]),
		2)
	{
		assert false, 'attention backward must reject a [1, 3, 4] q and a [1, 5, 4] merged'
	} else {
		assert err.msg().contains('got [1, 3, 4]'), err.msg()
	}
}

fn test_attention_backward_rejects_mismatched_tensor_shape() ! {
	input := attention_fixture[f64]([1, 2, 4], 0.1)!
	weight := attention_fixture[f64]([4, 4], 1.2)!
	cache := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2)!
	longer := vtl.ones[f64]([1, 3, 4])
	names := ['grad', 'q', 'k', 'v', 'merged']
	for bad, name in names {
		mut tensors := [input, cache.q, cache.k, cache.v, cache.merged]
		tensors[bad] = longer
		if _ := internal.attention_cpu_backward[f64](tensors[0], input, weight, weight, weight,
			weight, tensors[1], tensors[2], tensors[3], cache.attn_weights, tensors[4], 2)
		{
			assert false, 'attention backward must reject a [1, 3, 4] ${name} for a [1, 2, 4] input'
		} else {
			assert err.msg().contains('expected shape [1, 2, 4], got [1, 3, 4]'), '${name}: ${err.msg()}'
		}
	}
}

fn test_attention_backward_rejects_mismatched_attention_weights() ! {
	input := attention_fixture[f64]([1, 2, 4], 0.1)!
	weight := attention_fixture[f64]([4, 4], 1.2)!
	cache := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2)!
	one_head := vtl.ones[f64]([1, 1, 2, 2])
	if _ := internal.attention_cpu_backward[f64](input, input, weight, weight, weight, weight,
		cache.q, cache.k, cache.v, one_head, cache.merged, 2)
	{
		assert false, 'attention backward must reject [1, 1, 2, 2] attention weights for 2 heads'
	} else {
		assert err.msg().contains('unexpected attention weights shape [1, 1, 2, 2]'), err.msg()
	}
}

// Attention weights with the right head count and a wrong batch or sequence length are
// rejected as well.
fn test_attention_backward_rejects_attention_weights_of_another_size() ! {
	input := attention_fixture[f64]([1, 2, 4], 0.1)!
	weight := attention_fixture[f64]([4, 4], 1.2)!
	cache := internal.attention_cpu_forward[f64](input, weight, weight, weight, weight, 2)!
	for shape in [[2, 2, 2, 2], [1, 2, 3, 2], [1, 2, 2, 3]] {
		if _ := internal.attention_cpu_backward[f64](input, input, weight, weight, weight,
			weight, cache.q, cache.k, cache.v, vtl.ones[f64](shape), cache.merged, 2)
		{
			assert false, 'attention backward must reject ${shape} attention weights for a [1, 2, 4] input'
		} else {
			assert err.msg().contains('unexpected attention weights shape ${shape}'), err.msg()
		}
	}
}
