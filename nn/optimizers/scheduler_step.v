module optimizers

import math

// step_group_learning_rates advances a scheduler across optimizer parameter
// groups. `base_lrs` is indexed by group and holds each group's fixed base
// rate; `next_lr` computes a group's new rate from its BASE rate and the
// absolute training step; `apply` writes a rate to a group.
//
// Absolute-step schedulers such as StepLR and ExponentialLR include their
// cumulative decay exponent in `next_lr`. Passing an already-decayed current
// rate to them would compound the decay on every call, so the caller must
// retain the base rates and pass them on each step, as PyTorch does.
//
// Every rate is computed and validated before `apply` is called, so an
// invalid scheduled rate cannot leave the optimizer partially updated. The
// caller-supplied callback keeps this helper independent of the concrete
// optimizer type while still giving each group its own base rate.
pub fn step_group_learning_rates(base_lrs []f64, step int, next_lr fn (f64, int) f64, apply fn (int, f64) !) ![]f64 {
	if base_lrs.len == 0 {
		return error('scheduler step requires at least one parameter group')
	}
	mut updated := []f64{len: base_lrs.len}
	for i, base in base_lrs {
		if !math.is_finite(base) || base < 0.0 {
			return error('invalid base learning rate ${base} for group ${i}')
		}
		next := next_lr(base, step)
		if !math.is_finite(next) || next < 0.0 {
			return error('invalid scheduled learning rate ${next} for group ${i}')
		}
		updated[i] = next
	}
	for i, lr in updated {
		apply(i, lr) or {
			return error('failed to apply learning rate to group ${i}: ${err.msg()}')
		}
	}
	return updated
}

// SchedulerRunner tracks the absolute step for a set of parameter-group base
// rates, so each scheduled rate is applied exactly once per optimizer update.
pub struct SchedulerRunner {
	base_lrs []f64
mut:
	last_step int
}

// new_scheduler_runner creates a runner from each group's fixed base rate.
// Base rates must be finite and non-negative.
pub fn new_scheduler_runner(base_lrs []f64) !&SchedulerRunner {
	if base_lrs.len == 0 {
		return error('scheduler runner requires at least one parameter group')
	}
	for i, base in base_lrs {
		if !math.is_finite(base) || base < 0.0 {
			return error('invalid base learning rate ${base} for group ${i}')
		}
	}
	return &SchedulerRunner{
		base_lrs: base_lrs.clone()
	}
}

// current_step returns the absolute step the next `advance` call will use.
pub fn (r &SchedulerRunner) current_step() int {
	return r.last_step
}

// base_learning_rates returns a copy of the retained group base rates.
pub fn (r &SchedulerRunner) base_learning_rates() []f64 {
	return r.base_lrs.clone()
}

// advance applies the scheduler at `current_step()` to every group and then
// increments the step. All rates are computed and validated before any group
// is updated. If an apply callback fails, the step is not incremented, so the
// same step can be retried; scheduled rates are absolute functions of the base
// rate, making a retry idempotent for the groups that were already updated.
// Call once per optimizer update.
pub fn (mut r SchedulerRunner) advance(next_lr fn (f64, int) f64, apply fn (int, f64) !) ![]f64 {
	updated := step_group_learning_rates(r.base_lrs, r.last_step, next_lr, apply)!
	r.last_step++
	return updated
}
