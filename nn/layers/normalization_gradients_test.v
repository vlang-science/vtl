module layers

import math
import vtl
import vtl.autograd
import vtl.nn.internal

enum NormOp {
	rms
	layer
	softmax
	log_softmax
}

// Differentiate a weighted sum in f64, even when testing f32 kernels.
// A plain sum would give softmax a zero gradient for every input.
fn norm_loss(op NormOp, x &vtl.Tensor[f64], scale &vtl.Tensor[f64], bias &vtl.Tensor[f64], weights []f64) !f64 {
	y := match op {
		.rms { internal.rms_norm_forward(x, scale, scale.shape, 1e-5)! }
		.layer { internal.layer_norm_forward(x, scale, bias, 1e-5)! }
		.softmax { internal.softmax_forward(x, -1)! }
		.log_softmax { x.log_softmax(-1)! }
	}
	mut loss := 0.0
	for i, w in weights {
		loss += w * y.get_nth(i)
	}
	return loss
}

fn norm_differences(op NormOp, values []f64, width int, weights []f64) ![][]f64 {
	x := vtl.from_array(values.clone(), [2, width])!
	scale := vtl.ones[f64]([width])
	bias := vtl.zeros[f64]([width])
	mut inputs := [x]
	if op in [.rms, .layer] { inputs << scale }
	if op == .layer { inputs << bias }
	mut expected := [][]f64{}
	h := 1e-6
	for mut t in inputs {
		mut grad := []f64{len: t.size}
		for i in 0 .. t.size {
			original := t.get_nth(i)
			t.set_nth(i, original + h)
			plus := norm_loss(op, x, scale, bias, weights)!
			t.set_nth(i, original - h)
			minus := norm_loss(op, x, scale, bias, weights)!
			t.set_nth(i, original)
			grad[i] = (plus - minus) / (2 * h)
		}
		expected << grad
	}
	return expected
}

fn check_norm_gradients[T](op NormOp, width int) ! {
	// Binary fractions keep the inputs identical in both dtypes. The second
	// row has small variance relative to epsilon.
	mut values := []f64{len: 2 * width}
	mut weights := []f64{len: 2 * width}
	mut padded := []T{len: 4 * width, init: vtl.cast[T](91)}
	for i in 0 .. values.len {
		values[i] = if i < width { f64(i % 11 - 5) / 4 } else { 0.125 + f64(i % 3 - 1) / 1024 }
		weights[i] = f64((i * 5) % 13 - 6) / 8
		padded[2 * i] = vtl.cast[T](values[i])
	}
	storage := vtl.from_array(padded.clone(), [2, 2 * width])!
	view := storage.slice([]int{}, [0, 2 * width, 2])!
	dense := vtl.ascontiguousarray(view)
	assert !view.is_row_major_contiguous()
	assert dense.is_row_major_contiguous()
	expected := norm_differences(op, values, width, weights)!
	// Allow f32 reduction and log rounding, and f64 finite-difference error
	// near the low-variance row. Scale the tolerance for large gradients.
	tol := $if T is f32 { 3e-5 } $else { 2e-6 }
	for data in [view, dense] {
		ctx := autograd.ctx[T]()
		mut x := ctx.variable(data)
		w := ctx.variable(vtl.from_array(weights.map(vtl.cast[T](it)), data.shape)!,
			requires_grad: false
		)
		layer := match op {
			.rms { rms_norm_layer[T](ctx, [width], eps: 1e-5) }
			.layer { layer_norm_layer[T](ctx, [width], eps: 1e-5) }
			.softmax, .log_softmax { softmax_layer[T](ctx) }
		}
		mut leaves := [x]
		leaves << layer.variables()
		assert leaves.len == expected.len
		for pass in 0 .. 2 {
			if pass == 1 {
				for mut leaf in leaves { leaf.zero_grad() }
			}
			output := layer.forward(x)!
			// Tensor.log_softmax has no autograd gate. Check its values against
			// log(softmax(x)) and differentiate that composition.
			y := if op == .log_softmax { output.log()! } else { output }
			if op == .log_softmax {
				direct := data.log_softmax(-1)!
				for i in 0 .. data.size {
					assert math.abs(f64(y.value.get_nth(i)) - f64(direct.get_nth(i))) < tol
				}
			}
			mut loss := y.multiply(w)!.sum()!
			loss.backprop()!
			for j, leaf in leaves {
				assert leaf.grad.shape == leaf.value.shape
				for i, want in expected[j] {
					got := f64(leaf.grad.get_nth(i))
					assert math.abs(got - want) < tol * (1 + math.abs(want)), '${op} width=${width} pass=${pass} leaf=${j} index=${i}: got ${got}, expected ${want}'
				}
			}
			assert storage.to_array() == padded
			assert dense.to_array() == values.map(vtl.cast[T](it))
		}
	}
}

fn test_normalization_gradients_at_simd_boundaries() ! {
	for width in [7, 8, 9, 63, 64, 65] {
		for op in [NormOp.rms, .layer, .softmax, .log_softmax] {
			check_norm_gradients[f32](op, width)!
			check_norm_gradients[f64](op, width)!
		}
	}
}
