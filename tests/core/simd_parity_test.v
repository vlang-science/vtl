module core

import math
import vtl
import vtl.nn.internal

fn same_f64(a f64, b f64) bool {
	if math.is_nan(a) || math.is_nan(b) {
		return math.is_nan(a) && math.is_nan(b)
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		return a == b
	}
	return math.abs(a - b) <= 1e-12 * math.max(1.0, math.abs(b))
}

fn same_f32(a f32, b f32) bool {
	if math.is_nan(f64(a)) || math.is_nan(f64(b)) {
		return math.is_nan(f64(a)) && math.is_nan(f64(b))
	}
	if math.is_inf(f64(a), 0) || math.is_inf(f64(b), 0) {
		return a == b
	}
	return math.abs(f64(a) - f64(b)) <= 1e-5 * math.max(1.0, math.abs(f64(b)))
}

fn test_simd_binary_and_scalar_ops_parity_across_tail_lengths_f64() ! {
	for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127] {
		mut a_arr := []f64{len: n}
		mut b_arr := []f64{len: n}
		for i in 0 .. n {
			a_arr[i] = f64(i % 13 - 6) * 0.75 + 0.1
			b_arr[i] = f64(i % 7 - 3) * 0.5 + 2.25
		}
		if n >= 5 {
			a_arr[1] = math.nan()
			b_arr[2] = math.nan()
			a_arr[3] = math.inf(1)
			b_arr[4] = -0.0
		}
		a := vtl.from_array[f64](a_arr, [n])!
		b := vtl.from_array[f64](b_arr, [n])!

		add_t := a.add(b)!
		sub_t := a.subtract(b)!
		mul_t := a.multiply(b)!
		div_t := a.divide(b)!
		max_t := vtl.maximum_promoted[f64, f64, f64](a, b)!
		min_t := vtl.minimum_promoted[f64, f64, f64](a, b)!
		s := -1.75
		adds_t := a.add_scalar(s)!
		muls_t := a.multiply_scalar(s)!

		for i in 0 .. n {
			x := a_arr[i]
			y := b_arr[i]
			assert same_f64(add_t.get_nth(i), x + y)
			assert same_f64(sub_t.get_nth(i), x - y)
			assert same_f64(mul_t.get_nth(i), x * y)
			assert same_f64(div_t.get_nth(i), x / y)
			assert same_f64(max_t.get_nth(i), if x > y || x != x { x } else { y })
			assert same_f64(min_t.get_nth(i), if x < y || x != x { x } else { y })
			assert same_f64(adds_t.get_nth(i), x + s)
			assert same_f64(muls_t.get_nth(i), x * s)
		}
	}
}

fn test_simd_binary_and_scalar_ops_parity_across_tail_lengths_f32() ! {
	for n in [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
		mut a_arr := []f32{len: n}
		mut b_arr := []f32{len: n}
		for i in 0 .. n {
			a_arr[i] = f32(i % 11 - 5) * 0.5 + 0.25
			b_arr[i] = f32(i % 5 - 2) * 0.35 + 1.5
		}
		a := vtl.from_array[f32](a_arr, [n])!
		b := vtl.from_array[f32](b_arr, [n])!
		add_t := a.add(b)!
		sub_t := a.subtract(b)!
		mul_t := a.multiply(b)!
		div_t := a.divide(b)!
		s := f32(2.5)
		subs_t := a.subtract_scalar(s)!
		divs_t := a.divide_scalar(s)!
		for i in 0 .. n {
			x := a_arr[i]
			y := b_arr[i]
			assert same_f32(add_t.get_nth(i), x + y)
			assert same_f32(sub_t.get_nth(i), x - y)
			assert same_f32(mul_t.get_nth(i), x * y)
			assert same_f32(div_t.get_nth(i), x / y)
			assert same_f32(subs_t.get_nth(i), x - s)
			assert same_f32(divs_t.get_nth(i), x / s)
		}
	}
}

fn test_simd_parallel_large_tensor_sweep_parity() ! {
	n := 70_001
	mut a_arr := []f64{len: n}
	mut b_arr := []f64{len: n}
	for i in 0 .. n {
		a_arr[i] = f64(i % 29 - 14) * 0.25
		b_arr[i] = f64(i % 17 + 1) * 0.125
	}
	a := vtl.from_array[f64](a_arr, [n])!
	b := vtl.from_array[f64](b_arr, [n])!
	sum_t := a.add(b)!
	scaled_t := a.multiply_scalar(3.5)!
	for idx in [0, 1, 7, 16_383, 16_384, 16_385, 32_768, 65_535, 65_536, 70_000] {
		assert same_f64(sum_t.get_nth(idx), a_arr[idx] + b_arr[idx])
		assert same_f64(scaled_t.get_nth(idx), a_arr[idx] * 3.5)
	}
}

fn test_simd_vdot_inner_vecdot_parity_across_tail_lengths() ! {
	for n in [1, 3, 4, 5, 7, 8, 9, 15, 19, 37] {
		mut a_arr := []f64{len: n}
		mut b_arr := []f64{len: n}
		mut ref_dot := 0.0
		for i in 0 .. n {
			a_arr[i] = f64(i + 1) * 0.3 - 1.5
			b_arr[i] = f64(i % 7 - 3) * 0.4 + 0.2
			ref_dot += a_arr[i] * b_arr[i]
		}
		a := vtl.from_array[f64](a_arr, [n])!
		b := vtl.from_array[f64](b_arr, [n])!
		assert same_f64(vtl.vdot(a, b)!, ref_dot)
		assert same_f64(vtl.inner(a, b)!, ref_dot)
	}

	// Batched vecdot triggering parallel path (lines >= 256 && size >= 16384)
	lines := 260
	cols := 67
	mut va := []f64{len: lines * cols}
	mut vb := []f64{len: lines * cols}
	for r in 0 .. lines {
		for c in 0 .. cols {
			va[r * cols + c] = f64((r + c) % 11 - 5) * 0.25
			vb[r * cols + c] = f64((r * 3 + c) % 9 - 4) * 0.5
		}
	}
	ta := vtl.from_array[f64](va, [lines, cols])!
	tb := vtl.from_array[f64](vb, [lines, cols])!
	vd := vtl.vecdot(ta, tb)!
	assert vd.shape == [lines]
	for r in [0, 1, 127, 255, 259] {
		mut ref := 0.0
		for c in 0 .. cols {
			ref += va[r * cols + c] * vb[r * cols + c]
		}
		assert same_f64(vd.get_nth(r), ref)
	}
}

fn test_simd_activations_parity_across_tail_lengths() ! {
	for n in [1, 3, 4, 5, 7, 8, 9, 15, 17, 33] {
		mut x_f64 := []f64{len: n}
		mut g_f64 := []f64{len: n}
		mut x_f32 := []f32{len: n}
		mut g_f32 := []f32{len: n}
		for i in 0 .. n {
			v := f64(i % 9 - 4) * 0.35
			g := f64(i % 5 - 2) * 0.2 + 0.1
			x_f64[i] = v
			g_f64[i] = g
			x_f32[i] = f32(v)
			g_f32[i] = f32(g)
		}
		tx64 := vtl.from_array[f64](x_f64, [n])!
		tg64 := vtl.from_array[f64](g_f64, [n])!
		tx32 := vtl.from_array[f32](x_f32, [n])!
		tg32 := vtl.from_array[f32](g_f32, [n])!

		r64 := internal.relu[f64](tx64)
		dr64 := internal.deriv_relu[f64](tg64, tx64)!
		lr64 := internal.leaky_relu[f64](tx64, 0.1)
		dlr64 := internal.deriv_leaky_relu[f64](tg64, tx64, 0.1)!
		dt64 := internal.deriv_tanh[f64](tg64, tx64)!
		ds64 := internal.deriv_sigmoid[f64](tg64, tx64)!

		r32 := internal.relu[f32](tx32)
		dr32 := internal.deriv_relu[f32](tg32, tx32)!
		lr32 := internal.leaky_relu[f32](tx32, f32(0.1))
		dlr32 := internal.deriv_leaky_relu[f32](tg32, tx32, f32(0.1))!
		dt32 := internal.deriv_tanh[f32](tg32, tx32)!
		ds32 := internal.deriv_sigmoid[f32](tg32, tx32)!

		for i in 0 .. n {
			x64 := x_f64[i]
			g64 := g_f64[i]
			assert same_f64(r64.get_nth(i), if x64 < 0.0 { 0.0 } else { x64 })
			assert same_f64(dr64.get_nth(i), if x64 < 0.0 { 0.0 } else { g64 })
			assert same_f64(lr64.get_nth(i), if x64 < 0.0 { 0.1 * x64 } else { x64 })
			assert same_f64(dlr64.get_nth(i), if x64 < 0.0 { 0.1 * g64 } else { g64 })
			assert same_f64(dt64.get_nth(i), g64 * (1.0 - x64 * x64))
			assert same_f64(ds64.get_nth(i), g64 * x64 * (1.0 - x64))

			x32 := x_f32[i]
			g32 := g_f32[i]
			assert same_f32(r32.get_nth(i), if x32 < f32(0.0) { f32(0.0) } else { x32 })
			assert same_f32(dr32.get_nth(i), if x32 < f32(0.0) { f32(0.0) } else { g32 })
			assert same_f32(lr32.get_nth(i), if x32 < f32(0.0) { f32(0.1) * x32 } else { x32 })
			assert same_f32(dlr32.get_nth(i), if x32 < f32(0.0) { f32(0.1) * g32 } else { g32 })
			assert same_f32(dt32.get_nth(i), g32 * (f32(1.0) - x32 * x32))
			assert same_f32(ds32.get_nth(i), g32 * x32 * (f32(1.0) - x32))
		}
	}
}
