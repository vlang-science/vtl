module autograd

struct StepScratchAccum {
mut:
	loss_sum f64
	grad_ptr voidptr
}

fn test_step_arena_bounded_training_steps() {
	mut step_arena := StepArena.new(32 * 1024)
	defer {
		step_arena.free()
	}
	mut acc := StepScratchAccum{}
	mut initial_cap := 0
	for step in 0 .. 100 {
		step_arena.run_step(mut acc, fn (mut state StepScratchAccum) {
			grads := []f64{len: 256, init: f64(index) * 0.25}
			state.loss_sum += grads[255]
		})
		if step == 0 {
			assert step_arena.used() > 0
			initial_cap = step_arena.capacity()
		}
		step_arena.reset()
		assert step_arena.used() == 0
	}
	assert step_arena.capacity() == initial_cap
	assert acc.loss_sum == 100.0 * 63.75
}

fn test_step_arena_temp_step_reclaims() {
	mut step_arena := StepArena.new(32 * 1024)
	defer {
		step_arena.free()
	}
	mut acc := StepScratchAccum{}
	step_arena.run_step(mut acc, fn (mut state StepScratchAccum) {
		persistent := []f64{len: 32, init: f64(index)}
		state.grad_ptr = persistent.data
	})
	assert step_arena.owns(acc.grad_ptr)
	baseline := step_arena.used()

	step_arena.temp_step(mut acc, fn (mut state StepScratchAccum) {
		tmp := []f64{len: 512, init: f64(index)}
		state.loss_sum = tmp[511]
	})
	assert acc.loss_sum == 511.0
	assert step_arena.used() == baseline
}
