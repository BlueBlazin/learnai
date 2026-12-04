# BUG: pack_elementwise_params uses floor division (numel // 256) instead of ceiling division, skipping tail elements.
# ruff: noqa: F821


def pack_elementwise_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    w_offs = weight_offsets or {}
    numel = math.prod(kernel.output_shape) if kernel.output_shape else 1
    words: list[int] = [numel]
    for op_name in _ordered_external_operands(kernel):
        root = kernel.input_roots[op_name]
        byte_off = w_offs[root] if root in kernel.weight_inputs else arena_offsets[root]
        words.extend(
            _pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op_name], kernel.output_shape)
        )
    for out_name in kernel.outputs:
        words.append(arena_offsets[out_name] // 4)
    gx = max(1, numel // _WGSL_WORKGROUP_SIZE)
    return _pad_uniform_u32s(words), (gx, 1, 1)
