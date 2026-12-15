module vtl

import vtl.storage

// from_array_copy creates a tensor by copying `arr` into owned storage.
//
// The returned tensor never shares memory with `arr`: later mutations of
// either side are not visible to the other. `shape` must describe exactly
// `arr.len` elements, interpreted in row-major order. Use from_array_view when
// aliasing the caller's buffer is intended.
pub fn from_array_copy[T](arr []T, shape []int) !&Tensor[T] {
	return from_array[T](arr, shape)
}

// from_array_view wraps `arr` in a tensor without copying.
//
// The tensor borrows `arr` as its backing CPU buffer. The caller must keep
// `arr` alive for as long as the tensor is used, must not resize or append to
// it, and must expect mutations of either side to be visible through the
// other. `arr` must be exactly one row-major contiguous buffer for `shape`
// (`arr.len` equals the shape's element count); strided buffers use
// from_borrowed with explicit strides, and independent tensors use
// from_array_copy.
pub fn from_array_view[T](arr []T, shape []int) !&Tensor[T] {
	count := storage.element_count(shape)!
	if count != arr.len {
		return error('array length ${arr.len} does not match shape ${shape} (${count} elements); use from_array_copy for a copy')
	}
	view := storage.contiguous[T](arr, shape)!
	mut tensor := view.as_borrowed_tensor()!
	if shape.len == 0 {
		// Rank-0 tensors created by from_array/tensor carry a [1] stride;
		// keep that convention so scalar tensors look the same everywhere.
		tensor.strides = [1]
	}
	return tensor
}

// to_array_copy returns an independent, row-major flat copy of the tensor.
//
// This is the explicit copying counterpart of to_array_view and works for
// every layout, including strided and column-major tensors. Mutating the
// returned array never changes the tensor.
pub fn (t &Tensor[T]) to_array_copy() []T {
	if t.is_row_major_contiguous() {
		return t.data.data[..t.size].clone()
	}
	mut arr := []T{cap: t.size}
	mut iter := t.iterator()
	for {
		val, _ := iter.next() or { break }
		arr << val
	}
	return arr
}

// to_array_view returns a zero-copy []T over the tensor's CPU storage.
//
// The slice aliases the tensor buffer: writes through the slice are visible in
// the tensor and writes to the tensor are visible through the slice. The
// tensor must outlive the slice, and the slice must not be appended to or
// resized because its capacity may extend beyond the tensor's logical span.
//
// Only row-major contiguous tensors are eligible, where logical row-major
// order equals physical order. Strided or column-major tensors are rejected
// with an error; use to_array_copy for those layouts.
pub fn (t &Tensor[T]) to_array_view() ![]T {
	if !t.is_row_major_contiguous() {
		return error('to_array_view requires a row-major contiguous tensor (memory ${t.memory}, shape ${t.shape}, strides ${t.strides}); use to_array_copy instead')
	}
	if t.size < 0 || t.size > t.data.data.len {
		return error('tensor size ${t.size} exceeds its storage of ${t.data.data.len} elements')
	}
	return t.data.data[..t.size]
}
