module optimizers

import math
import vtl
import vtl.autograd

fn test_step_group_learning_rates_uses_each_groups_base_rate() ! {
	scheduler := step_lr[f64](2, 0.5)
	mut applied := []f64{len: 2}
	updated := step_group_learning_rates([0.1, 0.01], 3,
		fn [scheduler] (lr f64, step int) f64 {
			return scheduler.next_lr(lr, step)
		},
		fn [mut applied] (group int, lr f64) ! {
			applied[group] = lr
		})!
	assert updated == [0.05, 0.005]
	assert applied == [0.05, 0.005]
}

fn test_step_group_learning_rates_keeps_stable_rate_between_decay_steps() ! {
	scheduler := step_lr[f64](2, 0.5)
	base_rates := [0.1]
	apply := fn (group int, lr f64) ! {}
	next := fn [scheduler] (base f64, step int) f64 {
		return scheduler.next_lr(base, step)
	}

	assert step_group_learning_rates(base_rates, 2, next, apply)! == [0.05]
	assert step_group_learning_rates(base_rates, 3, next, apply)! == [0.05]
	assert step_group_learning_rates(base_rates, 4, next, apply)! == [0.025]
}

fn test_step_group_learning_rates_rejects_empty_group_list() ! {
	step_group_learning_rates([]f64{}, 0,
		fn (lr f64, step int) f64 {
			return lr
		},
		fn (group int, lr f64) ! {}) or {
		assert err.msg().contains('at least one parameter group')
		return
	}
	assert false, 'an empty group list should be rejected'
}

fn test_step_group_learning_rates_rejects_invalid_base_rate() ! {
	mut calls := 0
	step_group_learning_rates([0.1, -0.1], 0,
		fn (lr f64, step int) f64 {
			return lr
		},
		fn [mut calls] (group int, lr f64) ! {
			calls++
		}) or {
		assert err.msg().contains('invalid base learning rate')
		assert calls == 0
		return
	}
	assert false, 'a negative current rate should be rejected'
}

fn test_step_group_learning_rates_rejects_invalid_scheduled_rate() ! {
	mut calls := 0
	step_group_learning_rates([0.1, 0.01], 0,
		fn (lr f64, step int) f64 {
			return -1.0
		},
		fn [mut calls] (group int, lr f64) ! {
			calls++
		}) or {
		assert err.msg().contains('invalid scheduled learning rate')
		assert calls == 0
		return
	}
	assert false, 'a negative scheduled rate should be rejected'
}

fn test_step_group_learning_rates_rejects_non_finite_current_rates() ! {
	for rate in [math.nan(), math.inf(1)] {
		mut calls := 0
		step_group_learning_rates([rate], 0,
			fn (lr f64, step int) f64 {
				return lr
			},
			fn [mut calls] (group int, lr f64) ! {
				calls++
			}) or {
			assert err.msg().contains('invalid base learning rate')
			assert calls == 0
			continue
		}
		assert false, 'non-finite current rate should be rejected'
	}
}

fn test_step_group_learning_rates_rejects_non_finite_scheduled_rates() ! {
	for rate in [math.nan(), math.inf(1)] {
		mut calls := 0
		step_group_learning_rates([0.1], 0,
			fn [rate] (lr f64, step int) f64 {
				return rate
			},
			fn [mut calls] (group int, lr f64) ! {
				calls++
			}) or {
			assert err.msg().contains('invalid scheduled learning rate')
			assert calls == 0
			continue
		}
		assert false, 'non-finite scheduled rate should be rejected'
	}
}

fn test_step_group_learning_rates_propagates_apply_errors() ! {
	step_group_learning_rates([0.1, 0.01], 0,
		fn (lr f64, step int) f64 {
			return lr
		},
		fn (group int, lr f64) ! {
			if group == 1 {
				return error('group 1 is read-only')
			}
		}) or {
		assert err.msg().contains('failed to apply learning rate to group 1')
		assert err.msg().contains('group 1 is read-only')
		return
	}
	assert false, 'apply errors should be propagated'
}

fn test_step_group_learning_rates_updates_adam_groups() ! {
	c := autograd.ctx[f64]()
	p0 := c.variable(vtl.from_1d([1.0])!)
	p1 := c.variable(vtl.from_1d([1.0])!)
	mut opt := adam_optimizer[f64](learning_rate: 0.001)
	fast_group := opt.add_param_group([p0], learning_rate: 0.1)!
	slow_group := opt.add_param_group([p1], learning_rate: 0.01)!
	scheduler := step_lr[f64](2, 0.5)

	step_group_learning_rates([0.1, 0.01], 2,
		fn [scheduler] (lr f64, step int) f64 {
			return scheduler.next_lr(lr, step)
		},
		fn [mut opt] (group int, lr f64) ! {
			opt.set_group_learning_rate(group, lr)!
		})!

	assert opt.group_learning_rate(fast_group)! == 0.05
	assert opt.group_learning_rate(slow_group)! == 0.005
}

fn test_scheduler_runner_advances_one_step_per_apply() ! {
	mut runner := new_scheduler_runner([0.1])!
	assert runner.current_step() == 0
	assert runner.base_learning_rates() == [0.1]
	scheduler := step_lr[f64](2, 0.5)
	next := fn [scheduler] (lr f64, step int) f64 {
		return scheduler.next_lr(lr, step)
	}
	mut applied := []f64{len: 3}
	assert runner.advance(next, fn [mut applied] (group int, lr f64) ! {
		applied[0] = lr
	})! == [0.1]
	assert runner.current_step() == 1
	assert runner.advance(next, fn [mut applied] (group int, lr f64) ! {
		applied[1] = lr
	})! == [0.1]
	assert runner.advance(next, fn [mut applied] (group int, lr f64) ! {
		applied[2] = lr
	})! == [0.05]
	assert runner.current_step() == 3
	assert applied == [0.1, 0.1, 0.05]
}

fn test_scheduler_runner_keeps_step_when_apply_fails() ! {
	mut runner := new_scheduler_runner([0.1, 0.2])!
	next := fn (lr f64, step int) f64 {
		return lr
	}
	mut calls := []int{len: 1}
	apply := fn [mut calls] (group int, lr f64) ! {
		calls[0]++
		if group == 1 {
			return error('group 1 is read-only')
		}
	}
	if _ := runner.advance(next, apply) {
		assert false, 'an apply failure should be reported'
	} else {
		assert err.msg().contains('failed to apply learning rate to group 1')
		assert err.msg().contains('group 1 is read-only')
	}
	assert calls[0] == 2
	assert runner.current_step() == 0
}

fn test_new_scheduler_runner_rejects_invalid_rates() {
	if _ := new_scheduler_runner([]f64{}) {
		assert false, 'an empty group list should be rejected'
	}
	if _ := new_scheduler_runner([-0.1]) {
		assert false, 'a negative base rate should be rejected'
	}
	if _ := new_scheduler_runner([math.nan()]) {
		assert false, 'a NaN base rate should be rejected'
	}
	if _ := new_scheduler_runner([math.inf(1)]) {
		assert false, 'an infinite base rate should be rejected'
	}
}

fn test_all_optimizers_expose_learning_rate_accessors() ! {
	mut sgd_opt := sgd[f64](learning_rate: 0.1)
	assert sgd_opt.get_learning_rate() == 0.1
	sgd_opt.set_learning_rate(0.2)!
	assert sgd_opt.get_learning_rate() == 0.2
	mut adam_opt := adam_optimizer[f64](learning_rate: 0.1)
	adam_opt.set_learning_rate(0.2)!
	assert adam_opt.get_learning_rate() == 0.2
	mut adamw_opt := adamw[f64](learning_rate: 0.1)
	adamw_opt.set_learning_rate(0.2)!
	assert adamw_opt.get_learning_rate() == 0.2
	mut rmsprop_opt := rmsprop[f64](learning_rate: 0.1)
	rmsprop_opt.set_learning_rate(0.2)!
	assert rmsprop_opt.get_learning_rate() == 0.2
	mut adagrad_opt := adagrad[f64](learning_rate: 0.1)
	adagrad_opt.set_learning_rate(0.2)!
	assert adagrad_opt.get_learning_rate() == 0.2
	mut nadam_opt := nadam_optimizer[f64](learning_rate: 0.1)
	nadam_opt.set_learning_rate(0.2)!
	assert nadam_opt.get_learning_rate() == 0.2
	mut radam_opt := radam_optimizer[f64](learning_rate: 0.1)
	radam_opt.set_learning_rate(0.2)!
	assert radam_opt.get_learning_rate() == 0.2
	if _ := sgd_opt.set_learning_rate(-0.1) {
		assert false, 'a negative learning rate should be rejected'
	}
	if _ := sgd_opt.set_learning_rate(math.inf(1)) {
		assert false, 'an infinite learning rate should be rejected'
	}
	assert sgd_opt.get_learning_rate() == 0.2
}

fn test_scheduled_learning_rate_changes_sgd_weights() ! {
	c := autograd.ctx[f64]()
	mut p := c.variable(vtl.from_1d([1.0])!)
	mut opt := sgd[f64](learning_rate: 0.4)
	opt.params << p
	mut runner := new_scheduler_runner([opt.get_learning_rate()])!
	scheduler := step_lr[f64](1, 0.5)
	next := fn [scheduler] (lr f64, step int) f64 {
		return scheduler.next_lr(lr, step)
	}
	apply := fn [mut opt] (group int, lr f64) ! {
		opt.set_learning_rate(lr)!
	}
	p.grad.set_nth(0, 1.0)
	runner.advance(next, apply)!
	opt.update()!
	assert math.abs(p.value.get_nth(0) - 0.6) < 1e-12
	p.grad.set_nth(0, 1.0)
	runner.advance(next, apply)!
	opt.update()!
	assert math.abs(p.value.get_nth(0) - 0.4) < 1e-12
	p.grad.set_nth(0, 1.0)
	runner.advance(next, apply)!
	opt.update()!
	assert math.abs(p.value.get_nth(0) - 0.3) < 1e-12
}
