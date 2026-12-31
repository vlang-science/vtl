module vtl

import math

fn approx_f64(a f64, b f64, tol f64) bool {
	diff := math.abs(a - b)
	scale := math.max(1.0, math.max(math.abs(a), math.abs(b)))
	return diff <= tol * scale
}

fn test_inplace_ops_contiguous_and_non_multiple_of_4() ! {
	for n in [0, 1, 2, 3, 4, 5, 7, 13, 65] {
		mut a_data := []f64{len: n}
		mut b_data := []f64{len: n}
		for i in 0 .. n {
			a_data[i] = f64(i + 1) * 0.5
			b_data[i] = f64(i + 2) * 0.25
		}
		mut a := from_1d(a_data)!
		b := from_1d(b_data)!
		a.add_inplace(b)!
		for i in 0 .. n {
			assert approx_f64(a.get_nth(i), a_data[i] + b_data[i], 1e-13)
		}
		a.sub_inplace(b)!
		for i in 0 .. n {
			assert approx_f64(a.get_nth(i), a_data[i], 1e-13)
		}
		a.mul_inplace(b)!
		for i in 0 .. n {
			assert approx_f64(a.get_nth(i), a_data[i] * b_data[i], 1e-13)
		}
		a.div_inplace(b)!
		for i in 0 .. n {
			assert approx_f64(a.get_nth(i), a_data[i], 1e-13)
		}
		a.scale_inplace(3.0)
		for i in 0 .. n {
			assert approx_f64(a.get_nth(i), a_data[i] * 3.0, 1e-13)
		}
		a.axpy_inplace(-2.0, b)!
		for i in 0 .. n {
			assert approx_f64(a.get_nth(i), a_data[i] * 3.0 - 2.0 * b_data[i], 1e-13)
		}
	}
}

fn test_inplace_ops_shape_mismatch_errors() ! {
	mut a := from_1d([1.0, 2.0, 3.0])!
	b := from_1d([1.0, 2.0])!
	if _ := a.add_inplace(b) {
		assert false, 'expected shape mismatch error'
	}
	if _ := a.axpy_inplace(1.0, b) {
		assert false, 'expected shape mismatch error'
	}
}
