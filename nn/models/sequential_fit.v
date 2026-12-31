module models

import math
import vtl
import vtl.autograd

// FitConfig configures `Sequential.fit`.
@[params]
pub struct FitConfig {
pub:
	epochs        int = 1
	max_grad_norm f64
	zero_grad     bool = true
}

// silu adds a SiLU (Swish) activation layer to the network, matching PyTorch's
// `nn.SiLU` naming convention.
pub fn (mut nn Sequential[T]) silu() {
	nn.swish()
}

// fit runs a full-batch training loop for `config.epochs` iterations and
// returns the per-epoch scalar loss history. `step_fn` advances the optimizer
// (and optional LR scheduler) after gradients are computed and optionally clipped.
pub fn (mut nn Sequential[T]) fit(x &vtl.Tensor[T], y &vtl.Tensor[T], mut params []&autograd.Variable[T], step_fn fn () !, config FitConfig) ![]f64 {
	if config.epochs <= 0 {
		return error('Sequential.fit: epochs must be positive, got ${config.epochs}')
	}
	if config.max_grad_norm < 0.0 || !math.is_finite(config.max_grad_norm) {
		return error('Sequential.fit: max_grad_norm must be finite and non-negative')
	}
	nn.train()
	mut history := []f64{cap: config.epochs}
	for _ in 0 .. config.epochs {
		if config.zero_grad {
			for mut param in params {
				param.zero_grad()
			}
		}
		input := nn.info.ctx.variable(x, requires_grad: false)
		output := nn.forward(input)!
		mut loss_var := nn.loss(output, y)!
		history << f64(loss_var.value.get_nth(0))
		loss_var.backprop()!
		if config.max_grad_norm > 0.0 {
			clip_params_l2_norm(mut params, config.max_grad_norm)
		}
		step_fn()!
	}
	return history
}

// evaluate computes the forward loss on `(x, y)` in eval mode without running
// backpropagation, restoring the previous training mode before returning.
pub fn (mut nn Sequential[T]) evaluate(x &vtl.Tensor[T], y &vtl.Tensor[T]) !f64 {
	prev_training := nn.training
	nn.eval()
	defer {
		if prev_training {
			nn.train()
		} else {
			nn.eval()
		}
	}
	input := nn.info.ctx.variable(x, requires_grad: false)
	output := nn.forward(input)!
	loss_var := nn.loss(output, y)!
	return f64(loss_var.value.get_nth(0))
}

fn clip_params_l2_norm[T](mut params []&autograd.Variable[T], max_norm f64) {
	mut ssq := 0.0
	for p in params {
		if !p.requires_grad {
			continue
		}
		for i in 0 .. p.grad.size {
			g := f64(p.grad.get_nth(i))
			ssq += g * g
		}
	}
	total_norm := math.sqrt(ssq)
	if total_norm > max_norm && total_norm > 0.0 {
		scale := T(max_norm / total_norm)
		for mut p in params {
			if !p.requires_grad {
				continue
			}
			p.grad.scale_inplace(scale)
		}
	}
}
