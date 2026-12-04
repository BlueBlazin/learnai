# BUG: pack_matmul_params swaps workgroup grid axes (gy, gx, gz) instead of (gx=ceil(N/16), gy=ceil(M/16), gz=batch_count), truncating rectangular outputs.
# ruff: noqa: F821


def pack_matmul_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    w_offs = weight_offsets or {}
    _, epilogue = _extract_matmul_and_epilogue(kernel)
    m, n, k, batch_count, h_count, a_spec, b_spec = _matmul_geometry(kernel, arena_offsets, w_offs)
    words: list[int] = [m, n, k, h_count, *a_spec, *b_spec]

    epilogue_ext: list[str] = []
    node_set = set(kernel.nodes)
    for node_name in epilogue:
        for inp in kernel.node_map[node_name].inputs:
            if inp in node_set or kernel.node_map[inp].op == "const":
                continue
            if inp not in epilogue_ext:
                epilogue_ext.append(inp)

    for op_name in epilogue_ext:
        root = kernel.input_roots[op_name]
        byte_off = w_offs[root] if root in kernel.weight_inputs else arena_offsets[root]
        words.extend(
            _pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op_name], kernel.output_shape)
        )

    for out_name in kernel.outputs:
        words.append(arena_offsets[out_name] // 4)

    gx = max(1, (n + _WGSL_TILE - 1) // _WGSL_TILE)
    gy = max(1, (m + _WGSL_TILE - 1) // _WGSL_TILE)
    gz = max(1, batch_count)
    return _pad_uniform_u32s(words), (gy, gx, gz)
