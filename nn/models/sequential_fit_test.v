module models

import math
import rand
import vtl
import vtl.nn.optimizers

fn test_sequential_silu_gradcheck_finite_diff() ! {
	rand.seed([u32(42), 1337])
	mut model := sequential[f64]()
	model.input([2])
	model.linear(4)
	model.silu()
	model.linear(1)
	model.mse_loss()

	x := vtl.from_array([0.3, -0.7, 1.2, 0.5, -0.4, 0.9], [3, 2])!
	y := vtl.from_array([0.5, -0.2, 0.8], [3, 1])!

	mut opt := optimizers.adam_optimizer[f64](learning_rate: 0.01)
	opt.build_params(model.info.layers)

	// Analytical gradients
	for mut p in opt.params {
		p.zero_grad()
	}
	inp := model.info.ctx.variable(x, requires_grad: false)
	out := model.forward(inp)!
	mut loss_v := model.loss(out, y)!
	loss_v.backprop()!

	eps := 1e-6
	mut max_rel_err := 0.0
	for p in opt.params {
		for idx in 0 .. p.value.size {
			orig := p.value.get_nth(idx)
			p.value.set_nth(idx, orig + eps)
			loss_plus := model.evaluate(x, y)!
			p.value.set_nth(idx, orig - eps)
			loss_minus := model.evaluate(x, y)!
			p.value.set_nth(idx, orig)

			fd := (loss_plus - loss_minus) / (2.0 * eps)
			grad := p.grad.get_nth(idx)
			denom := math.max(1e-6, math.max(math.abs(fd), math.abs(grad)))
			rel_err := math.abs(fd - grad) / denom
			if rel_err > max_rel_err {
				max_rel_err = rel_err
			}
		}
	}
	assert max_rel_err < 1e-5, 'finite-difference gradcheck failed: max_rel_err=${max_rel_err}'
}

fn test_sequential_fit_xor_convergence() ! {
	rand.seed([u32(42), 1337])
	mut model := sequential[f64]()
	model.input([2])
	model.linear(8)
	model.tanh()
	model.linear(1)
	model.mse_loss()

	x := vtl.from_array([
		0.0,
		0.0,
		0.0,
		1.0,
		1.0,
		0.0,
		1.0,
		1.0,
	], [4, 2])!
	y := vtl.from_array([0.0, 1.0, 1.0, 0.0], [4, 1])!

	mut opt := optimizers.adam_optimizer[f64](learning_rate: 0.05)
	opt.build_params(model.info.layers)
	mut params := opt.params.clone()
	history := model.fit(x, y, mut params, fn [mut opt] () ! {
		opt.update()!
	}, epochs: 600, max_grad_norm: 5.0)!
	assert history.len == 600
	assert history.last() < history.first() * 0.05, 'XOR loss did not decrease: first=${history.first()} last=${history.last()}'

	// Verify 100% classification accuracy on XOR (threshold 0.5)
	final_loss := model.evaluate(x, y)!
	assert final_loss < 0.05, 'XOR final_loss too high: ${final_loss}'
	inp := model.info.ctx.variable(x, requires_grad: false)
	preds := model.forward(inp)!
	mut correct := 0
	for i in 0 .. 4 {
		pred_label := if preds.value.get_nth(i) >= 0.5 { 1.0 } else { 0.0 }
		if pred_label == y.get_nth(i) {
			correct++
		}
	}
	assert correct == 4, 'XOR accuracy ${correct}/4 < 100%'
}
