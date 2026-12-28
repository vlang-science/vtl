module internal

import math

// The three checked products behind the attention kernel: `nn` is A[m, k] @ B[k, n], `nt` is
// A[m, k] @ B[n, k]^T and `tn` is A[k, m]^T @ B[k, n]. BLAS sums them in f32; an element that
// leaves the f32 range must come back as the f64 sum, scaled and then cast.

fn matmul_index_a(kind string, i int, p int, m int, k int) int {
	return if kind == 'tn' { p * m + i } else { i * k + p }
}

fn matmul_index_b(kind string, p int, j int, n int, k int) int {
	return if kind == 'nt' { j * k + p } else { p * n + j }
}

// matmul_expected sums every element in f64, scales it and casts it.
fn matmul_expected(kind string, a []f32, b []f32, m int, n int, k int, scale f64) []f32 {
	mut c := []f32{len: m * n}
	for i in 0 .. m {
		for j in 0 .. n {
			mut sum := f64(0)
			for p in 0 .. k {
				sum += f64(a[matmul_index_a(kind, i, p, m, k)]) * f64(b[matmul_index_b(kind,
					p, j, n, k)])
			}
			c[i * n + j] = f32(sum * scale)
		}
	}
	return c
}

fn matmul_checked(kind string, a []f32, b []f32, m int, n int, k int, scale f64) []f32 {
	mut c := []f32{len: m * n}
	product := match kind {
		'nn' { AttentionProduct.nn }
		'nt' { AttentionProduct.nt }
		else { AttentionProduct.tn }
	}
	attention_matmul[f32](product, a, b, m, n, k, scale, mut c)
	return c
}

// check_matmul_cell fills A and B with small distinct values, makes the products of element
// (1, 2) at p = 0 and p = 1 equal to `av` * `b0` and `av` * `b1`, and compares
// every element with the f64 sum. m, n and k all differ, so a wrong index shows.
fn check_matmul_cell(kind string, av f32, b0 f32, b1 f32, scale f64) {
	m, n, k := 2, 3, 4
	label := '${kind} a=${av} b=${b0},${b1} scale=${scale}'
	mut a := []f32{len: m * k}
	mut b := []f32{len: k * n}
	for i in 0 .. a.len {
		a[i] = f32(0.6 * math.sin(0.3 + 0.37 * f64(i)) + 0.05 * f64(i % 3))
	}
	for i in 0 .. b.len {
		b[i] = f32(0.6 * math.sin(1.9 + 0.41 * f64(i)) + 0.05 * f64(i % 2))
	}
	a[matmul_index_a(kind, 1, 0, m, k)] = av
	a[matmul_index_a(kind, 1, 1, m, k)] = av
	b[matmul_index_b(kind, 0, 2, n, k)] = b0
	b[matmul_index_b(kind, 1, 2, n, k)] = b1
	want := matmul_expected(kind, a, b, m, n, k, scale)
	got := matmul_checked(kind, a, b, m, n, k, scale)
	for i in 0 .. want.len {
		assert !math.is_nan(f64(want[i])), '${label}: fixture element ${i} is NaN'
		if math.is_inf(f64(want[i]), 0) {
			assert got[i] == want[i], '${label}[${i}]: got ${got[i]}, want ${want[i]}'
			continue
		}
		diff := math.abs(f64(got[i]) - f64(want[i]))
		limit := 1e-4 * (1.0 + math.abs(f64(want[i])))
		assert diff <= limit, '${label}[${i}]: got ${got[i]}, want ${want[i]}'
	}
}

// Products of 1e40 and -1e40 are +inf and -inf in f32 and add up to NaN; the f64 sum is the
// small rest of the row.
fn test_attention_matmul_recomputes_opposite_overflowing_products() {
	for kind in ['nn', 'nt', 'tn'] {
		check_matmul_cell(kind, 1e20, 1e20, -1e20, 1.0)
		check_matmul_cell(kind, 1e20, 1e20, -1e20, 0.5)
	}
}

// Two products of 2.89e38 add up to +inf in f32; half their sum fits. Two products of
// -2.89e38 add up to -inf, and half their sum fits as well.
fn test_attention_matmul_scales_before_casting() {
	for kind in ['nn', 'nt', 'tn'] {
		check_matmul_cell(kind, 1.7e19, 1.7e19, 1.7e19, 0.5)
		check_matmul_cell(kind, 1.7e19, -1.7e19, -1.7e19, 0.5)
	}
}

// A sum that does not fit even after scaling stays infinite, with its sign.
fn test_attention_matmul_keeps_a_true_overflow() {
	for kind in ['nn', 'nt', 'tn'] {
		check_matmul_cell(kind, 1.7e19, 1.7e19, 1.7e19, 1.0)
		check_matmul_cell(kind, 3e19, -3e19, -3e19, 0.5)
	}
}

// For an integer element type the scale is applied to the sum in f64 and the result is cast.
// A scale below 1 cast to the type by itself is 0, which would zero every element.
fn test_attention_matmul_scales_integer_sums_in_f64() {
	for kind in [AttentionProduct.nn, .nt, .tn] {
		// A = diag(10, 20), B = [[10, 3], [0, 20]]: the product depends on the kind.
		want := match kind {
			.nn { [50, 15, 0, 200] }
			.nt { [50, 0, 30, 200] }
			.tn { [50, 15, 0, 200] }
		}
		mut c := []int{len: 4}
		attention_matmul[int](kind, [10, 0, 0, 20], [10, 3, 0, 20], 2, 2, 2, 0.5, mut
			c)
		assert c == want, '${kind} int: got ${c}, want ${want}'
		mut wide := []i64{len: 4}
		attention_matmul[i64](kind, [i64(10), 0, 0, 20], [i64(10), 3, 0, 20], 2, 2, 2,
			0.5, mut wide)
		assert wide == want.map(i64(it)), '${kind} i64: got ${wide}, want ${want}'
		// 1 / sqrt(2) truncates: 100 * 0.7071 is 70, 400 * 0.7071 is 282.
		mut root := []int{len: 4}
		attention_matmul[int](kind, [10, 0, 0, 20], [10, 0, 0, 20], 2, 2, 2, 1.0 / math.sqrt(2.0), mut
			root)
		assert root == [70, 0, 0, 282], '${kind} int root: got ${root}'
		mut plain := []int{len: 4}
		attention_matmul[int](kind, [10, 0, 0, 20], [10, 0, 0, 20], 2, 2, 2, 1.0, mut
			plain)
		assert plain == [100, 0, 0, 400], '${kind} int unscaled: got ${plain}'
	}
}

// An integer sum can be outside the element type's range while the scaled result fits: the sum
// and the scaling are in f64, and only the result is cast.
fn test_attention_matmul_integer_sum_outside_the_type() {
	scale := 1.0 / math.sqrt(2.0)
	for kind in [AttentionProduct.nn, .nt, .tn] {
		// 16 * 16 = 256 is above u8's 255; 256 * 0.7071 is 181.
		mut small := []u8{len: 4}
		attention_matmul[u8](kind, [u8(16), 0, 0, 16], [u8(16), 0, 0, 16], 2, 2, 2, scale, mut
			small)
		assert small == [u8(181), 0, 0, 181], '${kind} u8: got ${small}'
		// 50000 * 50000 = 2.5e9 is above i32's 2147483647; 2.5e9 * 0.7071 is 1767766952.
		mut wide := []i32{len: 4}
		attention_matmul[i32](kind, [i32(50000), 0, 0, 50000], [i32(50000), 0, 0, 50000],
			2, 2, 2, scale, mut wide)
		assert wide == [i32(1767766952), 0, 0, 1767766952], '${kind} i32: got ${wide}'
	}
}

// Ordinary elements are the BLAS result times the scale.
fn test_attention_matmul_scales_ordinary_products() {
	for kind in ['nn', 'nt', 'tn'] {
		check_matmul_cell(kind, 0.25, 0.25, -0.75, 1.0)
		check_matmul_cell(kind, 0.25, 0.25, -0.75, 0.5)
	}
}
