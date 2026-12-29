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
