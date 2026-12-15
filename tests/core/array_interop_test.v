module core

import vtl

fn test_copy_import_round_trip_and_independence() ! {
	mut source := [f64(1), 2, 3, 4]
	t := vtl.from_array_copy(source, [2, 2])!
	assert t.shape == [2, 2]
	assert t.to_array_copy() == [f64(1), 2, 3, 4]

	source[0] = 99
	assert t.get_nth(0) == 1

	mut exported := t.to_array_copy()
	exported[1] = 99
	assert t.get_nth(1) == 2
}

fn test_copy_export_preserves_logical_order_for_strided() ! {
	t := vtl.from_array([1, 2, 3, 4, 5, 6], [2, 3])!
	transposed := t.transpose([1, 0])!
	assert transposed.shape == [3, 2]
	assert transposed.to_array_copy() == [1, 4, 2, 5, 3, 6]
}

fn test_view_import_aliases_buffer() ! {
	mut backing := [f64(1), 2, 3, 4]
	mut t := vtl.from_array_view(backing, [2, 2])!
	assert t.shape == [2, 2]
	assert t.strides == [2, 1]

	backing[0] = 99
	assert t.get_nth(0) == 99

	t.set_nth(1, 77)
	assert backing[1] == 77
}

fn test_view_export_aliases_tensor() ! {
	mut t := vtl.from_array([f64(1), 2, 3, 4], [2, 2])!
	mut view := t.to_array_view()!
	assert view == [f64(1), 2, 3, 4]

	view[2] = 42
	assert t.get_nth(2) == 42

	t.set_nth(3, 7)
	assert view[3] == 7
}

fn test_view_export_row_slice_uses_storage_offset() ! {
	t := vtl.from_array([f64(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [
		4,
		4,
	])!
	sliced := t.slice([1, 3])!
	assert sliced.shape == [2, 4]
	assert sliced.to_array_view()! == [f64(4), 5, 6, 7, 8, 9, 10, 11]
}

fn test_view_export_rejects_strided() ! {
	t := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3])!
	transposed := t.transpose([1, 0])!
	if _ := transposed.to_array_view() {
		assert false, 'strided tensor must be rejected'
	}
}

fn test_view_export_rejects_col_major() ! {
	t := vtl.from_array([f64(1), 2, 3, 4, 5, 6], [2, 3], memory: .col_major)!
	if _ := t.to_array_view() {
		assert false, 'column-major tensor must be rejected'
	}
}

fn test_view_import_rejects_length_mismatch() {
	arr := [f64(1), 2, 3]
	if _ := vtl.from_array_view(arr, [2, 2]) {
		assert false, 'length mismatch must be rejected'
	}
}

fn test_view_import_rejects_negative_shape() {
	arr := [f64(1), 2]
	if _ := vtl.from_array_view(arr, [-1, 2]) {
		assert false, 'negative shape must be rejected'
	}
}

fn test_empty_tensor_round_trips() ! {
	t := vtl.from_array_view([]f64{}, [0, 3])!
	assert t.shape == [0, 3]
	assert t.size == 0
	assert t.strides == [3, 1]
	assert t.to_array_view()!.len == 0
	assert t.to_array_copy() == []f64{}
}

fn test_integer_and_boolean_views() ! {
	mut ints := [i32(1), -2, 3]
	int_tensor := vtl.from_array_view(ints, [3])!
	assert int_tensor.to_array_copy() == [i32(1), -2, 3]
	ints[1] = 20
	assert int_tensor.get_nth(1) == 20

	mut flags := [true, false, true, true]
	bool_tensor := vtl.from_array_view(flags, [2, 2])!
	flags[0] = false
	assert !bool_tensor.get_nth(0)
	assert bool_tensor.to_array_view()! == [false, false, true, true]
}

fn test_scalar_view_round_trips() ! {
	mut value := [f64(5)]
	t := vtl.from_array_view(value, [])!
	assert t.shape == []
	assert t.size == 1
	assert t.strides == [1]
	value[0] = 8
	assert t.get_nth(0) == 8
	assert t.to_array_view()! == [f64(8)]
}
