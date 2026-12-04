# BUG: pack_reduction_params launches only outer_size workgroups instead of outer_size * inner_size, dropping inner slices on non-last-axis reductions.
# ruff: noqa: F821


def pack_reduction_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    w_offs = weight_offsets or {}
    prologue, red_name, scalar_epi, full_epi = _partition_reduction_kernel(kernel)
    red_node = kernel.node_map[red_name]
    red_in_node = kernel.node_map[red_node.inputs[0]]
    assert red_in_node.type is not None and red_node.type is not None
    full_shape = red_in_node.type.shape
    red_out_shape = red_node.type.shape
    axis_info = _reduction_axis_info(full_shape, red_node.attrs.get("dim", None))
    if axis_info is None:
        raise GraphError(f"unsupported multi-axis reduction in {kernel.name!r}")
    outer_size, reduce_size, inner_size = axis_info

    words: list[int] = [outer_size, reduce_size, inner_size]
    scalar_set = set(scalar_epi)
    full_nodes = set(prologue) | {red_name} | set(full_epi)
    for op_name in _ordered_external_operands(kernel):
        root = kernel.input_roots[op_name]
        byte_off = w_offs[root] if root in kernel.weight_inputs else arena_offsets[root]
        vd = kernel.input_views[op_name]
        if any(op_name in kernel.node_map[n].inputs for n in full_nodes):
            words.extend(_pack_dynamic_view_u32s(byte_off // 4, vd, full_shape))
        if any(op_name in kernel.node_map[n].inputs for n in scalar_set):
            words.extend(_pack_dynamic_view_u32s(byte_off // 4, vd, red_out_shape))
    for out_name in kernel.outputs:
        words.append(arena_offsets[out_name] // 4)
    gx = max(1, outer_size)
    return _pad_uniform_u32s(words), (gx, 1, 1)
