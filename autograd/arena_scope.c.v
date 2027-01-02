module autograd

import arena

// StepArena wraps V's standard library `vlib/arena` for step-scoped temporary
// allocations during autograd forward/backward passes without GC pressure.
@[noinit]
pub struct StepArena {
mut:
	backing arena.Arena
}

// StepArena.new creates a reusable thread-local step arena backed by `vlib/arena`.
// Release resources with `free()` when the training loop completes.
pub fn StepArena.new(chunk_size int) StepArena {
	size := if chunk_size > 0 { chunk_size } else { 64 * 1024 }
	return StepArena{
		backing: arena.new(chunk_size: size)
	}
}

// run_step executes `work(mut ctx)` while this step arena is active on the current thread.
// Call `reset()` at the end of each optimization step to reuse memory without heap growth.
pub fn (mut a StepArena) run_step[T](mut ctx T, work fn (mut T)) {
	a.backing.push()
	defer {
		a.backing.pop()
	}
	work(mut ctx)
}

// temp_step executes `work(mut ctx)` inside a nested temporary arena mark and
// reclaims all scratch allocations immediately when the scope returns.
pub fn (mut a StepArena) temp_step[T](mut ctx T, work fn (mut T)) {
	mark := a.backing.temp_begin()
	a.backing.push()
	defer {
		a.backing.pop()
		a.backing.temp_end(mark)
	}
	work(mut ctx)
}

// used returns the bytes currently allocated in the step arena.
pub fn (a &StepArena) used() int {
	return a.backing.used()
}

// capacity returns the committed capacity of the step arena in bytes.
pub fn (a &StepArena) capacity() int {
	return a.backing.capacity()
}

// owns reports whether `ptr` points inside this step arena.
pub fn (a &StepArena) owns(ptr voidptr) bool {
	return a.backing.owns(ptr)
}

// reset reclaims all step-scoped scratch allocations while retaining one chunk for reuse.
pub fn (mut a StepArena) reset() {
	a.backing.reset()
}

// free releases all memory owned by the step arena.
pub fn (mut a StepArena) free() {
	a.backing.free()
}
