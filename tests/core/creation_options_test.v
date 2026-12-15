module core

import vtl

fn test_creation_options_accept_only_cpu() ! {
	vtl.zeros_on[f64]([2], device: 'cpu')!
	vtl.zeros_on[f64]([2], device: 'vulkan:0') or {
		assert err.msg().contains('not available for tensor creation'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'accelerator device should be rejected'
}

fn test_creation_options_validate_shape() ! {
	vtl.validate_creation_shape[f64]([])!
	vtl.validate_creation_shape[f64]([0, 3])!
	vtl.validate_creation_shape[f64]([-1, 2]) or {
		assert err.msg().contains('non-negative'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'negative dimension should be rejected'
}

fn test_creation_options_reject_shape_overflow() ! {
	vtl.zeros_on[f64]([2_000_000_000, 2_000_000_000]) or {
		assert err.msg().contains('overflow'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'overflowing shape should be rejected'
}

fn test_creation_options_reject_element_count_overflow() ! {
	vtl.zeros_on[u8]([max_int, 2]) or {
		assert err.msg().contains('product overflows'), 'unexpected error: ${err.msg()}'
		return
	}
	assert false, 'overflowing element count should be rejected'
}

fn test_creation_helpers_preserve_values_and_memory_format() ! {
	zeros := vtl.zeros_on[f64]([2, 2], memory: .col_major)!
	assert zeros.memory == .col_major
	assert zeros.strides == [1, 2]
	assert zeros.to_array() == [f64(0), 0, 0, 0]

	ones := vtl.ones_on[f64]([2, 2], memory: .col_major)!
	assert ones.memory == .col_major
	assert ones.strides == [1, 2]
	assert ones.to_array() == [f64(1), 1, 1, 1]

	full := vtl.full_on[f64]([3], 0.5, memory: .col_major)!
	assert full.memory == .col_major
	assert full.strides == [1]
	assert full.to_array() == [f64(0.5), 0.5, 0.5]
}

fn test_creation_options_defaults() {
	options := vtl.CreationOptions{}
	assert options.device == 'cpu'
	assert options.memory == .row_major

	line_options := vtl.LinspaceOptions{}
	assert line_options.endpoint
	assert line_options.device == 'cpu'
	assert line_options.memory == .row_major

	log_options := vtl.LogspaceOptions{}
	assert log_options.endpoint
	assert log_options.base == 10.0
	assert log_options.device == 'cpu'
	assert log_options.memory == .row_major
}

fn test_creation_on_helpers_default_to_cpu_row_major() ! {
	eye := vtl.eye_on[f64](2, 3, 0)!
	assert eye.memory == .row_major
	assert eye.shape == [2, 3]
	assert eye.to_array() == [f64(1), 0, 0, 0, 1, 0]

	identity := vtl.identity_on[f64](2)!
	assert identity.to_array() == [f64(1), 0, 0, 1]

	sequence := vtl.arange_on[f64](0.0, 1.0, 0.5)!
	assert sequence.to_array() == [f64(0), 0.5]

	line := vtl.linspace_on[f64](0.0, 1.0, 3)!
	assert line.to_array() == [f64(0), 0.5, 1.0]

	log_line := vtl.logspace_on[f64](0.0, 2.0, 3)!
	assert log_line.to_array() == [f64(1), 10, 100]

	x := vtl.from_1d([1, 2])!
	y := vtl.from_1d([3, 4, 5])!
	x_grid, y_grid := vtl.meshgrid_on(x, y)!
	assert x_grid.shape == [3, 2]
	assert y_grid.shape == [3, 2]
	assert x_grid.to_array() == [1, 2, 1, 2, 1, 2]
	assert y_grid.to_array() == [3, 3, 4, 4, 5, 5]

	grids := vtl.meshgrid_n_on([x, y], .ij)!
	assert grids[0].shape == [2, 3]
	assert grids[1].shape == [2, 3]

	dense := vtl.indices_on([2, 3])!
	assert dense.shape == [2, 2, 3]
	assert dense.to_array() == [0, 0, 0, 1, 1, 1, 0, 1, 2, 0, 1, 2]

	sparse := vtl.indices_sparse_on([2, 3])!
	assert sparse[0].shape == [2, 1]
	assert sparse[1].shape == [1, 3]
}

fn test_creation_on_helpers_honor_explicit_dtype() ! {
	floats := vtl.linspace_on[f32](0.0, 1.0, 3)!
	assert floats.dtype() == vtl.DType.float32
	assert floats.to_array() == [f32(0), 0.5, 1]

	integers := vtl.arange_on[i64](2.0, 8.0, 2.0)!
	assert integers.dtype() == vtl.DType.int64
	assert integers.to_array() == [i64(2), 4, 6]

	bytes := vtl.eye_on[u8](2, 2, 0)!
	assert bytes.dtype() == vtl.DType.uint8
	assert bytes.to_array() == [u8(1), 0, 0, 1]
}

fn test_creation_on_helpers_preserve_memory_format() ! {
	eye := vtl.eye_on[f64](2, 3, 0, memory: .col_major)!
	assert eye.memory == .col_major
	assert eye.strides == [1, 2]
	assert eye.get([1, 1]) == 1.0

	sequence := vtl.arange_on[f64](0.0, 3.0, 1.0, memory: .col_major)!
	assert sequence.memory == .col_major

	line := vtl.linspace_on[f64](0.0, 1.0, 3, memory: .col_major)!
	assert line.memory == .col_major

	log_line := vtl.logspace_on[f64](0.0, 2.0, 3, memory: .col_major)!
	assert log_line.memory == .col_major

	x := vtl.from_1d([1, 2])!
	y := vtl.from_1d([3, 4])!
	x_grid, _ := vtl.meshgrid_on(x, y, memory: .col_major)!
	assert x_grid.memory == .col_major

	dense := vtl.indices_on([2, 3], memory: .col_major)!
	assert dense.memory == .col_major

	sparse := vtl.indices_sparse_on([2, 3], memory: .col_major)!
	for coordinate in sparse {
		assert coordinate.memory == .col_major
	}
}

fn test_creation_on_helpers_handle_scalar_and_empty_shapes() ! {
	scalar := vtl.zeros_on[f64]([])!
	assert scalar.shape == []
	assert scalar.size == 1
	assert scalar.get_nth(0) == 0.0

	empty := vtl.ones_on[f64]([0, 3])!
	assert empty.shape == [0, 3]
	assert empty.size == 0

	empty_eye := vtl.eye_on[f64](0, 3, 0)!
	assert empty_eye.shape == [0, 3]

	empty_range := vtl.arange_on[f64](0.0, 0.0, 1.0)!
	assert empty_range.shape == [0]

	empty_line := vtl.linspace_on[f64](0.0, 1.0, 0)!
	assert empty_line.shape == [0]

	single := vtl.logspace_on[f64](2.0, 9.0, 1)!
	assert single.to_array() == [f64(100)]

	x := vtl.from_1d([1])!
	y := vtl.from_1d([2])!
	x_grid, _ := vtl.meshgrid_on(x, y)!
	assert x_grid.shape == [1, 1]

	empty_dims := vtl.indices_on([])!
	assert empty_dims.shape == [0]

	zero_dim := vtl.indices_sparse_on([0, 3])!
	assert zero_dim[0].shape == [0, 1]
	assert zero_dim[1].shape == [1, 3]
}

fn test_creation_on_helpers_reject_invalid_ranges() {
	if _ := vtl.linspace_on[f64](0.0, 1.0, -1) {
		assert false, 'linspace_on must reject a negative sample count'
	}
	if _ := vtl.logspace_on[f64](0.0, 1.0, 3, base: 0.0) {
		assert false, 'logspace_on must reject a non-positive base'
	}
	if _ := vtl.arange_on[f64](0.0, 1.0, 0.0) {
		assert false, 'arange_on must reject a zero step'
	}
}

fn test_creation_on_helpers_reject_shape_overflow() {
	if _ := vtl.eye_on[f64](max_int, 2, 0) {
		assert false, 'eye_on must reject an overflowing element count'
	}
	if _ := vtl.indices_on([max_int, 2, 2]) {
		assert false, 'indices_on must reject an overflowing shape'
	}
}

fn test_creation_on_helpers_reject_accelerator_device() {
	if _ := vtl.zeros_on[f64]([2], device: 'cuda') {
		assert false, 'zeros_on must reject cuda'
	}
	if _ := vtl.ones_on[f64]([2], device: 'cuda') {
		assert false, 'ones_on must reject cuda'
	}
	if _ := vtl.full_on[f64]([2], 1.0, device: 'cuda') {
		assert false, 'full_on must reject cuda'
	}
	if _ := vtl.eye_on[f64](2, 2, 0, device: 'cuda') {
		assert false, 'eye_on must reject cuda'
	}
	if _ := vtl.identity_on[f64](2, device: 'cuda') {
		assert false, 'identity_on must reject cuda'
	}
	if _ := vtl.arange_on[f64](0.0, 1.0, 1.0, device: 'cuda') {
		assert false, 'arange_on must reject cuda'
	}
	if _ := vtl.linspace_on[f64](0.0, 1.0, 2, device: 'cuda') {
		assert false, 'linspace_on must reject cuda'
	}
	if _ := vtl.logspace_on[f64](0.0, 1.0, 2, device: 'cuda') {
		assert false, 'logspace_on must reject cuda'
	}
	x := vtl.from_1d([1, 2])!
	if _, _ := vtl.meshgrid_on(x, x, device: 'cuda') {
		assert false, 'meshgrid_on must reject cuda'
	}
	if _ := vtl.meshgrid_n_on([x], .ij, device: 'cuda') {
		assert false, 'meshgrid_n_on must reject cuda'
	}
	if _ := vtl.indices_on([2], device: 'cuda') {
		assert false, 'indices_on must reject cuda'
	}
	if _ := vtl.indices_sparse_on([2], device: 'cuda') {
		assert false, 'indices_sparse_on must reject cuda'
	}
}

fn test_creation_on_device_error_is_explicit() {
	vtl.eye_on[f64](2, 2, 0, device: 'vulkan:0') or {
		assert err.msg().contains('not available for tensor creation')
		return
	}
	assert false, 'expected an explicit accelerator device error'
}
