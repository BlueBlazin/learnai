# BUG: emit_matmul_wgsl hardcodes row-major indexing (bk * params.N + col) for B instead of params.b_rs and params.b_cs, breaking transposed weights.
# ruff: noqa: F821


def emit_matmul_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str:
    if offsets is not None:
        for out in kernel.outputs:
            if out not in offsets:
                raise GraphError(f"missing output offset for {out!r}")

    mm_name, epilogue = _extract_matmul_and_epilogue(kernel)
    mm_node = kernel.node_map[mm_name]
    a_op, b_op = mm_node.inputs[0], mm_node.inputs[1]
    a_buf = "weights" if kernel.input_roots[a_op] in kernel.weight_inputs else "arena"
    b_buf = "weights" if kernel.input_roots[b_op] in kernel.weight_inputs else "arena"

    fields: list[str] = [
        "M", "N", "K", "h_count",
        "a_off", "a_s0", "a_s1", "a_rs", "a_cs",
        "b_off", "b_s0", "b_s1", "b_rs", "b_cs",
    ]
    epilogue_ext: list[str] = []
    node_set = set(kernel.nodes)
    for n in epilogue:
        for inp in kernel.node_map[n].inputs:
            if inp in node_set or kernel.node_map[inp].op == "const":
                continue
            if inp not in epilogue_ext:
                epilogue_ext.append(inp)

    expr_map: dict[str, str] = {mm_name: "acc"}
    for n, nd in kernel.node_map.items():
        if nd.op == "const":
            arr = np.asarray(nd.attrs["value"])
            if nd.type is not None and nd.type.dtype == "bool":
                expr_map[n] = "true" if bool(arr.reshape(-1)[0]) else "false"
            else:
                expr_map[n] = _wgsl_f32_literal(float(arr.reshape(-1)[0]))

    epi_lines: list[str] = []
    for i, op_name in enumerate(epilogue_ext):
        root = kernel.input_roots[op_name]
        buf = "weights" if root in kernel.weight_inputs else "arena"
        vd = kernel.input_views[op_name]
        mode, axes = _view_axis_plan(vd, kernel.output_shape)
        read_e = _dynamic_view_wgsl(buf, f"ep{i}", mode, len(axes), "idx", fields)
        op_nd = kernel.node_map[op_name]
        vname = f"ep_in_{i}"
        if op_nd.type is not None and op_nd.type.dtype == "bool":
            epi_lines.append(f"        let {vname}: bool = ({read_e} != 0.0);")
        else:
            epi_lines.append(f"        let {vname}: f32 = {read_e};")
        expr_map[op_name] = vname

    for idx_n, n in enumerate(epilogue):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, expr_map)
        vname = f"ep_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        epi_lines.append(f"        let {vname}: {wtype} = {rhs};")
        expr_map[n] = vname

    for oi, out_name in enumerate(kernel.outputs):
        f_out = f"out{oi}_off"
        fields.append(f_out)
        nd = kernel.node_map[out_name]
        val_e = expr_map[out_name]
        if nd.type is not None and nd.type.dtype == "bool":
            val_e = f"select(0.0, 1.0, {val_e})"
        epi_lines.append(f"        arena[params.{f_out} + idx] = {val_e};")

    params_struct = _params_struct_wgsl(fields)
    t = _WGSL_TILE
    lines = [
        params_struct,
        "",
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;",
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;",
        "@group(0) @binding(2) var<uniform> params: Params;",
        f"var<workgroup> tile_a: array<f32, {t * t}>;",
        f"var<workgroup> tile_b: array<f32, {t * t}>;",
        "",
        _WGSL_MATH_HELPERS,
        f"@compute @workgroup_size({t}, {t}, 1)",
        "fn main(",
        "    @builtin(workgroup_id) wid: vec3<u32>,",
        "    @builtin(local_invocation_id) lid: vec3<u32>,",
        ") {",
        f"    let row: u32 = wid.y * {t}u + lid.y;",
        f"    let col: u32 = wid.x * {t}u + lid.x;",
        "    let b_idx: u32 = wid.z / params.h_count;",
        "    let h_idx: u32 = wid.z % params.h_count;",
        "    let a_base: u32 = params.a_off + b_idx * params.a_s0 + h_idx * params.a_s1;",
        "    let b_base: u32 = params.b_off + b_idx * params.b_s0 + h_idx * params.b_s1;",
        "    var acc: f32 = 0.0;",
        f"    let num_tiles: u32 = (params.K + {t - 1}u) / {t}u;",
        "    for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {",
        f"        let ak: u32 = ti * {t}u + lid.x;",
        f"        let bk: u32 = ti * {t}u + lid.y;",
        "        if (row < params.M && ak < params.K) {",
        f"            tile_a[lid.y * {t}u + lid.x] = {a_buf}[a_base + row * params.a_rs + ak * params.a_cs];",
        "        } else {",
        f"            tile_a[lid.y * {t}u + lid.x] = 0.0;",
        "        }",
        "        if (bk < params.K && col < params.N) {",
        f"            tile_b[lid.y * {t}u + lid.x] = {b_buf}[b_base + bk * params.N + col];",
        "        } else {",
        f"            tile_b[lid.y * {t}u + lid.x] = 0.0;",
        "        }",
        "        workgroupBarrier();",
        f"        for (var kk: u32 = 0u; kk < {t}u; kk = kk + 1u) {{",
        f"            acc = fma(tile_a[lid.y * {t}u + kk], tile_b[kk * {t}u + lid.x], acc);",
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (row < params.M && col < params.N) {",
        "        let idx: u32 = wid.z * params.M * params.N + row * params.N + col;",
        *epi_lines,
        "    }",
        "}",
    ]
    return "\n".join(lines) + "\n"
