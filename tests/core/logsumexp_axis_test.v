module core

import math
import vtl

fn assert_lse_close(actual f64, expected f64, tol f64) {
	assert !math.is_nan(actual) && !math.is_inf(actual, 0), 'non-finite ${actual}'
	diff := math.abs(actual - expected)
	limit := if expected == 0.0 { tol } else { tol * math.abs(expected) }
	assert diff <= limit, 'got ${actual:.17g}, expected ${expected:.17g}, diff ${diff:.3e}'
}

fn test_logsumexp_axis_and_keepdims() {
	t := vtl.from_2d([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])!
	// Last-axis dense fast path
	r1 := t.logsumexp([-1], false)!
	assert r1.shape == [2]
	assert_lse_close(r1.get([0]), 3.0 + math.log1p(math.exp(-1.0) + math.exp(-2.0)), 1e-14)
	assert_lse_close(r1.get([1]), 1000.0 + math.log(3.0), 1e-14)

	// Keepdims preserves axis as 1
	r1k := t.logsumexp([1], true)!
	assert r1k.shape == [2, 1]
	assert_lse_close(r1k.get([0, 0]), r1.get([0]), 1e-15)
	assert_lse_close(r1k.get([1, 0]), r1.get([1]), 1e-15)

	// Non-last axis reduction
	r0 := t.logsumexp([0], false)!
	assert r0.shape == [3]
	for c in 0 .. 3 {
		assert_lse_close(r0.get([c]), 1000.0, 1e-14)
	}

	// Empty axes reduces all elements to 0-D scalar
	rall := t.logsumexp([]int{}, false)!
	assert rall.shape == []int{}
	assert_lse_close(rall.get_nth(0), 1000.0 + math.log(3.0), 1e-14)

	rallk := t.logsumexp([]int{}, true)!
	assert rallk.shape == [1, 1]
	assert_lse_close(rallk.get([0, 0]), 1000.0 + math.log(3.0), 1e-14)

	// Input tensor must remain untouched
	assert t.get([0, 0]) == 1.0
	assert t.get([1, 2]) == 1000.0
}

fn test_logsumexp_multi_axis_and_noncontiguous() {
	base := vtl.from_array[f64]([0.0, -40.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
		[2, 2, 3])!
	// Multi-axis reduction [0, 2]
	r := base.logsumexp([0, 2], false)!
	assert r.shape == [2]
	// Compare against manual computation over j=0: base[0,0,*]=[0,-40,1] and base[1,0,*]=[5,6,7]
	ref0 := 7.0 + math.log1p(math.exp(6.0 - 7.0) + math.exp(5.0 - 7.0) + math.exp(1.0 - 7.0) +
		math.exp(0.0 - 7.0) + math.exp(-40.0 - 7.0))
	assert_lse_close(r.get([0]), ref0, 1e-13)

	// Transposed noncontiguous view must match contiguous copy
	tr := base.transpose([2, 0, 1])!
	assert !tr.is_row_major_contiguous()
	tr_copy := tr.copy(.row_major)
	out_tr := tr.logsumexp([1], false)!
	out_cp := tr_copy.logsumexp([1], false)!
	assert out_tr.shape == out_cp.shape
	for i in 0 .. out_tr.size {
		assert_lse_close(out_tr.get_nth(i), out_cp.get_nth(i), 1e-15)
	}

	// Sliced view
	sl := base.slice([0], [0], [1, 3])!
	out_sl := sl.logsumexp([-1], false)!
	assert_lse_close(out_sl.get_nth(0), 1.0 + math.log1p(math.exp(-41.0)), 1e-14)

	// Broadcasted zero-stride view
	vec := vtl.from_1d([1.0, 2.0])!
	bcast := vec.broadcast_to([3, 2])!
	out_bc := bcast.logsumexp([0], false)!
	assert out_bc.shape == [2]
	assert_lse_close(out_bc.get([0]), 1.0 + math.log(3.0), 1e-14)
	assert_lse_close(out_bc.get([1]), 2.0 + math.log(3.0), 1e-14)
}

fn test_logsumexp_special_values_empty_and_f32() {
	// NaN takes precedence over +inf regardless of order
	a := vtl.from_1d([math.inf(1), math.nan(), 0.0])!
	b := vtl.from_1d([math.nan(), math.inf(1), 0.0])!
	assert math.is_nan(a.logsumexp([0], false)!.get_nth(0))
	assert math.is_nan(b.logsumexp([0], false)!.get_nth(0))

	// +inf without NaN -> +inf; all -inf -> -inf
	c := vtl.from_1d([0.0, math.inf(1), math.inf(-1)])!
	assert math.is_inf(c.logsumexp([0], false)!.get_nth(0), 1)
	d := vtl.from_1d([math.inf(-1), math.inf(-1)])!
	assert math.is_inf(d.logsumexp([0], false)!.get_nth(0), -1)

	// Tiny tail [0, -40] preserves exp(-40)
	tail := vtl.from_1d([0.0, -40.0])!
	assert_lse_close(tail.logsumexp([0], false)!.get_nth(0), math.exp(-40.0), 1e-12)

	// Empty reduced dimension -> -inf
	e := vtl.empty[f64]([2, 0])
	er := e.logsumexp([1], false)!
	assert er.shape == [2]
	assert math.is_inf(er.get([0]), -1)
	assert math.is_inf(er.get([1]), -1)

	// 0-D scalar tensor
	sc := vtl.from_array[f64]([3.5], []int{})!
	assert sc.logsumexp([]int{}, false)!.get_nth(0) == 3.5

	// f32 support
	tf := vtl.from_2d[f32]([[f32(100.0), f32(100.0)], [f32(-50.0), f32(-50.0)]])!
	rf := tf.logsumexp([1], false)!
	assert_lse_close(f64(rf.get([0])), 100.0 + math.ln2, 1e-6)
	assert_lse_close(f64(rf.get([1])), -50.0 + math.ln2, 1e-6)

	// Error paths: integer dtype, invalid/duplicate axes, explicit axis on 0-D
	ti := vtl.from_1d([1, 2, 3])!
	if _ := ti.logsumexp([0], false) {
		assert false, 'expected integer logsumexp error'
	}
	if _ := tail.logsumexp([2], false) {
		assert false, 'expected out-of-bounds axis error'
	}
	if _ := tf.logsumexp([0, 0], false) {
		assert false, 'expected duplicate axis error'
	}
	if _ := sc.logsumexp([0], false) {
		assert false, 'expected 0-D explicit axis error'
	}
}

fn test_logsumexp_masked() {
	t := vtl.from_2d([[10.0, 2.0, 3.0], [1.0, 2.0, 3.0]])!
	// mask == true omits entry (MaskedArray convention)
	mask := vtl.from_2d([[true, false, false], [true, true, true]])!
	out := t.logsumexp_masked(mask, [1], false)!
	assert out.shape == [2]
	assert_lse_close(out.get([0]), 3.0 + math.log1p(math.exp(-1.0)), 1e-14)
	assert math.is_inf(out.get([1]), -1)

	// Broadcast mask [1, 3] across [2, 3]
	bmask := vtl.from_2d([[true, false, false]])!
	bout := t.logsumexp_masked(bmask, [1], true)!
	assert bout.shape == [2, 1]
	assert_lse_close(bout.get([0, 0]), 3.0 + math.log1p(math.exp(-1.0)), 1e-14)
	assert_lse_close(bout.get([1, 0]), 3.0 + math.log1p(math.exp(-1.0)), 1e-14)

	// f32, 0-D scalar, multi-axis, integer rejection, unbroadcastable mask, and oversized empty-axis overflow rejection
	t32 := vtl.from_2d([
		[f32(10.0), f32(2.0), f32(3.0)],
		[f32(1.0), f32(2.0), f32(3.0)],
	])!
	out32 := t32.logsumexp_masked(bmask, [0, 1], false)!
	assert out32.shape == []int{}
	assert math.abs(f64(out32.get_nth(0)) - (3.0 + math.log1p(1.0 + 2.0 * math.exp(-1.0)))) < 1e-5

	sc := vtl.from_array[f64]([2.5], []int{})!
	sc_m_t := vtl.from_array[bool]([true], []int{})!
	sc_m_f := vtl.from_array[bool]([false], []int{})!
	assert math.is_inf(sc.logsumexp_masked(sc_m_t, []int{}, false)!.get_nth(0), -1)
	assert sc.logsumexp_masked(sc_m_f, []int{}, false)!.get_nth(0) == 2.5

	ti := vtl.from_2d([[1, 2, 3], [4, 5, 6]])!
	if _ := ti.logsumexp_masked(bmask, [1], false) {
		assert false, 'expected integer logsumexp_masked error'
	}
	bad_mask := vtl.from_1d([true, false])!
	if _ := t.logsumexp_masked(bad_mask, [1], false) {
		assert false, 'expected unbroadcastable mask error'
	}
	huge_empty := vtl.empty[f64]([0]).broadcast_to([65536, 65536, 65536, 65536, 0])!
	if _ := huge_empty.logsumexp([-1], false) {
		assert false, 'expected overflow error for oversized empty reduction'
	}
	huge_mask := vtl.from_array[bool]([false], [1])!
	if _ := huge_empty.logsumexp_masked(huge_mask, [-1], false) {
		assert false, 'expected overflow error for oversized masked empty reduction'
	}
	empty_out := huge_empty.logsumexp([0, 1, 2, 3], false)!
	assert empty_out.shape == [0]
	empty_masked := huge_empty.logsumexp_masked(huge_mask, [0, 1, 2, 3], false)!
	assert empty_masked.shape == [0]
}

fn test_log_softmax_axis_stability_and_edges() {
	// Shifted large logits (regression [1e20, 1e20] -> [-ln2, -ln2])
	big := vtl.from_2d([[1e20, 1e20], [0.0, -40.0]])!
	out := big.log_softmax(-1)!
	assert out.shape == [2, 2]
	assert_lse_close(out.get([0, 0]), -math.ln2, 1e-14)
	assert_lse_close(out.get([0, 1]), -math.ln2, 1e-14)
	assert_lse_close(out.get([1, 0]), -math.exp(-40.0), 1e-12)
	assert_lse_close(out.get([1, 1]), -40.0 - math.exp(-40.0), 1e-14)

	// Non-last axis & transposed view
	m := vtl.from_2d([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])!
	ls0 := m.log_softmax(0)!
	mt := m.transpose([1, 0])!
	ls1_t := mt.log_softmax(1)!.transpose([1, 0])!
	for r in 0 .. 3 {
		for c in 0 .. 2 {
			assert_lse_close(ls0.get([r, c]), ls1_t.get([r, c]), 1e-14)
		}
	}

	// Special values: +inf tie (0 at first +inf, -inf elsewhere), NaN, all -inf
	sp := vtl.from_2d([[math.inf(1), math.inf(1), 0.0], [math.inf(-1), math.inf(-1), math.inf(-1)],
		[0.0, math.nan(), math.inf(1)]])!
	sp_out := sp.log_softmax(1)!
	assert sp_out.get([0, 0]) == 0.0
	assert math.is_inf(sp_out.get([0, 1]), -1)
	assert math.is_inf(sp_out.get([0, 2]), -1)
	for c in 0 .. 3 {
		assert math.is_nan(sp_out.get([1, c]))
		assert math.is_nan(sp_out.get([2, c]))
	}

	// f32 and error cases
	f := vtl.from_1d[f32]([f32(1e6), f32(1e6)])!
	fo := f.log_softmax(0)!
	assert_lse_close(f64(fo.get([0])), -math.ln2, 1e-6)
	sc := vtl.from_array[f64]([1.0], []int{})!
	if _ := sc.log_softmax(0) {
		assert false, 'expected 0-D log_softmax error'
	}
	if _ := big.log_softmax(2) {
		assert false, 'expected out-of-bounds axis error'
	}
	ti := vtl.from_1d([1, 2])!
	if _ := ti.log_softmax(0) {
		assert false, 'expected integer log_softmax error'
	}
}
