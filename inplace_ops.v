module vtl

// add_inplace computes `t += other` in place using a fast 4-wide unrolled
// contiguous loop when both tensors are dense row-major with matching shapes.
@[direct_array_access]
pub fn (mut t Tensor[T]) add_inplace(other &Tensor[T]) ! {
	t.ensure_inplace_compatible(other, 'add_inplace')!
	if is_dense_linear(t) && is_dense_linear(other) {
		n := t.size
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			t.data.data[i] += other.data.data[i]
			t.data.data[i + 1] += other.data.data[i + 1]
			t.data.data[i + 2] += other.data.data[i + 2]
			t.data.data[i + 3] += other.data.data[i + 3]
		}
		for ; i < n; i++ {
			t.data.data[i] += other.data.data[i]
		}
		return
	}
	mut it := t.iterator()
	mut other_it := other.iterator()
	for {
		val, pos := it.next() or { break }
		other_val, _ := other_it.next() or { break }
		t.set(pos, val + other_val)
	}
}

// sub_inplace computes `t -= other` in place using a fast 4-wide unrolled
// contiguous loop when both tensors are dense row-major with matching shapes.
@[direct_array_access]
pub fn (mut t Tensor[T]) sub_inplace(other &Tensor[T]) ! {
	t.ensure_inplace_compatible(other, 'sub_inplace')!
	if is_dense_linear(t) && is_dense_linear(other) {
		n := t.size
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			t.data.data[i] -= other.data.data[i]
			t.data.data[i + 1] -= other.data.data[i + 1]
			t.data.data[i + 2] -= other.data.data[i + 2]
			t.data.data[i + 3] -= other.data.data[i + 3]
		}
		for ; i < n; i++ {
			t.data.data[i] -= other.data.data[i]
		}
		return
	}
	mut it := t.iterator()
	mut other_it := other.iterator()
	for {
		val, pos := it.next() or { break }
		other_val, _ := other_it.next() or { break }
		t.set(pos, val - other_val)
	}
}

// mul_inplace computes `t *= other` in place using a fast 4-wide unrolled
// contiguous loop when both tensors are dense row-major with matching shapes.
@[direct_array_access]
pub fn (mut t Tensor[T]) mul_inplace(other &Tensor[T]) ! {
	t.ensure_inplace_compatible(other, 'mul_inplace')!
	if is_dense_linear(t) && is_dense_linear(other) {
		n := t.size
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			t.data.data[i] *= other.data.data[i]
			t.data.data[i + 1] *= other.data.data[i + 1]
			t.data.data[i + 2] *= other.data.data[i + 2]
			t.data.data[i + 3] *= other.data.data[i + 3]
		}
		for ; i < n; i++ {
			t.data.data[i] *= other.data.data[i]
		}
		return
	}
	mut it := t.iterator()
	mut other_it := other.iterator()
	for {
		val, pos := it.next() or { break }
		other_val, _ := other_it.next() or { break }
		t.set(pos, val * other_val)
	}
}

// div_inplace computes `t /= other` in place using a fast 4-wide unrolled
// contiguous loop when both tensors are dense row-major with matching shapes.
@[direct_array_access]
pub fn (mut t Tensor[T]) div_inplace(other &Tensor[T]) ! {
	t.ensure_inplace_compatible(other, 'div_inplace')!
	if is_dense_linear(t) && is_dense_linear(other) {
		n := t.size
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			t.data.data[i] /= other.data.data[i]
			t.data.data[i + 1] /= other.data.data[i + 1]
			t.data.data[i + 2] /= other.data.data[i + 2]
			t.data.data[i + 3] /= other.data.data[i + 3]
		}
		for ; i < n; i++ {
			t.data.data[i] /= other.data.data[i]
		}
		return
	}
	mut it := t.iterator()
	mut other_it := other.iterator()
	for {
		val, pos := it.next() or { break }
		other_val, _ := other_it.next() or { break }
		t.set(pos, val / other_val)
	}
}

// scale_inplace multiplies every element of `t` by `scalar` in place using a
// 4-wide unrolled loop on contiguous row-major storage.
@[direct_array_access]
pub fn (mut t Tensor[T]) scale_inplace(scalar T) {
	if is_dense_linear(t) {
		n := t.size
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			t.data.data[i] *= scalar
			t.data.data[i + 1] *= scalar
			t.data.data[i + 2] *= scalar
			t.data.data[i + 3] *= scalar
		}
		for ; i < n; i++ {
			t.data.data[i] *= scalar
		}
		return
	}
	mut it := t.iterator()
	for {
		val, pos := it.next() or { break }
		t.set(pos, val * scalar)
	}
}

// axpy_inplace computes `t += alpha * x` in place using a 4-wide unrolled loop
// on contiguous row-major storage with zero heap allocations.
@[direct_array_access]
pub fn (mut t Tensor[T]) axpy_inplace(alpha T, x &Tensor[T]) ! {
	t.ensure_inplace_compatible(x, 'axpy_inplace')!
	if is_dense_linear(t) && is_dense_linear(x) {
		n := t.size
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			t.data.data[i] += alpha * x.data.data[i]
			t.data.data[i + 1] += alpha * x.data.data[i + 1]
			t.data.data[i + 2] += alpha * x.data.data[i + 2]
			t.data.data[i + 3] += alpha * x.data.data[i + 3]
		}
		for ; i < n; i++ {
			t.data.data[i] += alpha * x.data.data[i]
		}
		return
	}
	mut it := t.iterator()
	mut x_it := x.iterator()
	for {
		val, pos := it.next() or { break }
		x_val, _ := x_it.next() or { break }
		t.set(pos, val + alpha * x_val)
	}
}

fn (t &Tensor[T]) ensure_inplace_compatible(other &Tensor[T], op string) ! {
	if t.shape != other.shape {
		return error('Tensor.${op}: shape mismatch ${t.shape} vs ${other.shape}')
	}
}
