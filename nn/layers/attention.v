module layers

import vtl
import vtl.autograd
import vtl.nn.internal
import vtl.nn.types

// MultiHeadAttentionLayer implements scaled dot-product multi-head attention.
//
// Input:    `[batch, seq_len, embed_dim]`
// Output:   `[batch, seq_len, embed_dim]`
//
// Computes attention across `num_heads` heads and projects back to `embed_dim`.
//
// Config options (via constructor parameters):
//   - `embed_dim` — model dimension (must be divisible by `num_heads`)
//   - `num_heads` — number of parallel attention heads
pub struct MultiHeadAttentionLayer[T] {
pub:
	embed_dim int
	num_heads int
	head_dim  int
pub mut:
	w_q &autograd.Variable[T] = unsafe { nil }
	w_k &autograd.Variable[T] = unsafe { nil }
	w_v &autograd.Variable[T] = unsafe { nil }
	w_o &autograd.Variable[T] = unsafe { nil }
}

// multihead_attention_layer creates a MultiHeadAttentionLayer.
pub fn multihead_attention_layer[T](ctx &autograd.Context[T], embed_dim int, num_heads int) types.Layer[T] {
	head_dim := if num_heads > 0 { embed_dim / num_heads } else { 0 }
	w_q := ctx.variable(internal.kaiming_uniform[T]([embed_dim, embed_dim]))
	w_k := ctx.variable(internal.kaiming_uniform[T]([embed_dim, embed_dim]))
	w_v := ctx.variable(internal.kaiming_uniform[T]([embed_dim, embed_dim]))
	w_o := ctx.variable(internal.kaiming_uniform[T]([embed_dim, embed_dim]))
	layer := &MultiHeadAttentionLayer[T]{
		embed_dim: embed_dim
		num_heads: num_heads
		head_dim:  head_dim
		w_q:       w_q
		w_k:       w_k
		w_v:       w_v
		w_o:       w_o
	}
	return types.layer[T](voidptr(layer), multi_head_attention_layer_output_shape_dispatch[T],
		multi_head_attention_layer_variables_dispatch[T],
		multi_head_attention_layer_forward_dispatch[T])
}

// output_shape exposes this operation as part of the public API.
pub fn (layer &MultiHeadAttentionLayer[T]) output_shape() []int {
	return [layer.embed_dim]
}

// variables exposes this operation as part of the public API.
pub fn (layer &MultiHeadAttentionLayer[T]) variables() []&autograd.Variable[T] {
	return [layer.w_q, layer.w_k, layer.w_v, layer.w_o]
}

// forward exposes this operation as part of the public API.
pub fn (layer &MultiHeadAttentionLayer[T]) forward(input &autograd.Variable[T]) !&autograd.Variable[T] {
	if input.value.shape.len != 3 {
		return error('multihead attention expects [batch, seq_len, embed_dim] input')
	}
	if layer.num_heads <= 0 || layer.embed_dim <= 0 || layer.embed_dim % layer.num_heads != 0
		|| layer.head_dim * layer.num_heads != layer.embed_dim {
		return error('embed_dim must be positive and divisible by num_heads')
	}
	if input.value.shape[2] != layer.embed_dim {
		return error('input embed_dim ${input.value.shape[2]} does not match layer embed_dim ${layer.embed_dim}')
	}
	cache := internal.attention_cpu_forward[T](input.value, layer.w_q.value, layer.w_k.value,
		layer.w_v.value, layer.w_o.value, layer.num_heads)!

	mut result := input.context.variable(cache.output)
	if input.requires_grad || layer.w_q.requires_grad || layer.w_k.requires_grad
		|| layer.w_v.requires_grad || layer.w_o.requires_grad {
		mut gate := attention_gate[T](input.value, layer.w_q.value, layer.w_k.value, layer.w_v.value,
			layer.w_o.value, layer.num_heads, layer.head_dim)
		gate.q = cache.q
		gate.k = cache.k
		gate.v = cache.v
		gate.attn_weights = cache.attn_weights
		gate.merged = cache.merged
		gate.cache(mut result, input, layer.w_q, layer.w_k, layer.w_v, layer.w_o)!
	}
	return result
}

fn multi_head_attention_layer_output_shape_dispatch[T](layer voidptr) []int {
	return unsafe { (&MultiHeadAttentionLayer[T](layer)).output_shape() }
}

fn multi_head_attention_layer_variables_dispatch[T](layer voidptr) []voidptr {
	vars := unsafe { (&MultiHeadAttentionLayer[T](layer)).variables() }
	return types.variable_ptrs_to_voidptrs[T](vars)
}

fn multi_head_attention_layer_forward_dispatch[T](layer voidptr, input voidptr) !voidptr {
	typed_input := unsafe { &autograd.Variable[T](input) }
	result := unsafe { (&MultiHeadAttentionLayer[T](layer)).forward(typed_input)! }
	return voidptr(result)
}

// AttentionGate defines a public data structure for this module.
pub struct AttentionGate[T] {
	input        &vtl.Tensor[T] = unsafe { nil }
	w_q          &vtl.Tensor[T] = unsafe { nil }
	w_k          &vtl.Tensor[T] = unsafe { nil }
	w_v          &vtl.Tensor[T] = unsafe { nil }
	w_o          &vtl.Tensor[T] = unsafe { nil }
	q            &vtl.Tensor[T] = unsafe { nil }
	k            &vtl.Tensor[T] = unsafe { nil }
	v            &vtl.Tensor[T] = unsafe { nil }
	attn_weights &vtl.Tensor[T] = unsafe { nil }
	merged       &vtl.Tensor[T] = unsafe { nil }
	num_heads    int
	head_dim     int
}

// attention_gate exposes this operation as part of the public API.
pub fn attention_gate[T](input &vtl.Tensor[T], w_q &vtl.Tensor[T], w_k &vtl.Tensor[T], w_v &vtl.Tensor[T], w_o &vtl.Tensor[T], num_heads int, head_dim int) &AttentionGate[T] {
	return &AttentionGate[T]{
		input:     input
		w_q:       w_q
		w_k:       w_k
		w_v:       w_v
		w_o:       w_o
		num_heads: num_heads
		head_dim:  head_dim
	}
}

// backward exposes this operation as part of the public API.
pub fn (g &AttentionGate[T]) backward(payload &autograd.Payload[T]) ![]&vtl.Tensor[T] {
	grad := payload.variable.grad
	$if T is f64 {
		if internal.attention_cuda_eligible() {
			return internal.attention_backward_cuda_f64(grad, g.input, g.w_q, g.w_k, g.w_v, g.w_o,
				g.q, g.k, g.v, g.attn_weights, g.merged, g.num_heads, g.head_dim)
		}
	}
	return internal.attention_cpu_backward[T](grad, g.input, g.w_q, g.w_k, g.w_v, g.w_o, g.q,
		g.k, g.v, g.attn_weights, g.merged, g.num_heads)
}

fn attention_gate_backward_dispatch[T](gate voidptr, payload voidptr) ![]voidptr {
	typed_payload := unsafe { &autograd.Payload[T](payload) }
	tensors := unsafe { (&AttentionGate[T](gate)).backward(typed_payload)! }
	return autograd.tensor_ptrs_to_voidptrs[T](tensors)
}

// cache exposes this operation as part of the public API.
pub fn (g &AttentionGate[T]) cache(mut result autograd.Variable[T], args ...autograd.CacheParam) ! {
	a := args[0]
	match a {
		autograd.Variable[T] {
			mut parents := []&autograd.Variable[T]{cap: args.len}
			for arg in args {
				match arg {
					autograd.Variable[T] {
						parents << arg
					}
					else {}
				}
			}
			autograd.register[T]('Attention', voidptr(g), attention_gate_backward_dispatch[T],
				result, parents)!
		}
		else {}
	}
}
