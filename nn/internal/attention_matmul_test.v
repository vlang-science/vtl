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

// Ordinary elements are the BLAS result times the scale.
fn test_attention_matmul_scales_ordinary_products() {
	for kind in ['nn', 'nt', 'tn'] {
		check_matmul_cell(kind, 0.25, 0.25, -0.75, 1.0)
		check_matmul_cell(kind, 0.25, 0.25, -0.75, 0.5)
	}
}
