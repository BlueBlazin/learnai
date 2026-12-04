# BUG: emit_reduction_wgsl initializes amax local_acc to 0.0 instead of -3.4028234e38, giving 0.0 on all-negative rows.
# ruff: noqa: F821


def emit_reduction_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str:
    if offsets is not None:
        for out in kernel.outputs:
            if out not in offsets:
                raise GraphError(f"missing output offset for {out!r}")

    prologue, red_name, scalar_epi, full_epi = _partition_reduction_kernel(kernel)
    red_node = kernel.node_map[red_name]
    red_in_node = kernel.node_map[red_node.inputs[0]]
    assert red_in_node.type is not None and red_node.type is not None
    full_shape = red_in_node.type.shape
    red_out_shape = red_node.type.shape
    is_sum = red_node.op == "sum"

    fields: list[str] = ["outer_size", "reduce_size", "inner_size"]
    ext_ops = _ordered_external_operands(kernel)

    const_exprs: dict[str, str] = {}
    for n, nd in kernel.node_map.items():
        if nd.op == "const":
            arr = np.asarray(nd.attrs["value"])
            if nd.type is not None and nd.type.dtype == "bool":
                const_exprs[n] = "true" if bool(arr.reshape(-1)[0]) else "false"
            else:
                const_exprs[n] = _wgsl_f32_literal(float(arr.reshape(-1)[0]))

    scalar_set = set(scalar_epi)
    full_nodes = set(prologue) | {red_name} | set(full_epi)
    ext_full_idx: dict[str, tuple[str, str, int]] = {}
    ext_scalar_idx: dict[str, tuple[str, str, int]] = {}

    for i, op_name in enumerate(ext_ops):
        root = kernel.input_roots[op_name]
        buf = "weights" if root in kernel.weight_inputs else "arena"
        vd = kernel.input_views[op_name]
        if any(op_name in kernel.node_map[n].inputs for n in full_nodes):
            mode, axes = _view_axis_plan(vd, full_shape)
            expr = _dynamic_view_wgsl(buf, f"fin{i}", mode, len(axes), "full_idx", fields)
            ext_full_idx[op_name] = (expr, mode, len(axes))
        if any(op_name in kernel.node_map[n].inputs for n in scalar_set):
            mode_s, axes_s = _view_axis_plan(vd, red_out_shape)
            expr_s = _dynamic_view_wgsl(buf, f"sin{i}", mode_s, len(axes_s), "row", fields)
            ext_scalar_idx[op_name] = (expr_s, mode_s, len(axes_s))

    out_fields: dict[str, str] = {}
    for oi, out_name in enumerate(kernel.outputs):
        f_out = f"out{oi}_off"
        fields.append(f_out)
        out_fields[out_name] = f_out

    pro_lines: list[str] = []
    pro_exprs: dict[str, str] = dict(const_exprs)
    for i, op_name in enumerate(ext_ops):
        if op_name in ext_full_idx:
            read_e = ext_full_idx[op_name][0]
            op_nd = kernel.node_map[op_name]
            vname = f"p_in_{i}"
            if op_nd.type is not None and op_nd.type.dtype == "bool":
                pro_lines.append(f"        let {vname}: bool = ({read_e} != 0.0);")
            else:
                pro_lines.append(f"        let {vname}: f32 = {read_e};")
            pro_exprs[op_name] = vname

    for idx_n, n in enumerate(prologue):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, pro_exprs)
        vname = f"p_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        pro_lines.append(f"        let {vname}: {wtype} = {rhs};")
        pro_exprs[n] = vname
        if n in out_fields:
            store_v = f"select(0.0, 1.0, {vname})" if wtype == "bool" else vname
            pro_lines.append(f"        arena[params.{out_fields[n]} + full_idx] = {store_v};")

    red_in_expr = pro_exprs[red_node.inputs[0]]
    init_val = "0.0"  # BUG: wrong identity for amax!
    acc_update = (
        f"        local_acc = local_acc + {red_in_expr};"
        if is_sum
        else f"        local_acc = max(local_acc, {red_in_expr});"
    )
    tree_combine = (
        "sdata[lid] = sdata[lid] + sdata[lid + stride];"
        if is_sum
        else "sdata[lid] = max(sdata[lid], sdata[lid + stride]);"
    )

    scalar_lines: list[str] = []
    scalar_exprs: dict[str, str] = dict(const_exprs)
    scalar_exprs[red_name] = "reduced_val"
    for i, op_name in enumerate(ext_ops):
        if op_name in ext_scalar_idx:
            read_e = ext_scalar_idx[op_name][0]
            op_nd = kernel.node_map[op_name]
            vname = f"s_in_{i}"
            if op_nd.type is not None and op_nd.type.dtype == "bool":
                scalar_lines.append(f"    let {vname}: bool = ({read_e} != 0.0);")
            else:
                scalar_lines.append(f"    let {vname}: f32 = {read_e};")
            scalar_exprs[op_name] = vname

    if red_name in out_fields:
        scalar_lines.append(
            f"    if (lid == 0u) {{ arena[params.{out_fields[red_name]} + row] = reduced_val; }}"
        )

    for idx_n, n in enumerate(scalar_epi):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, scalar_exprs)
        vname = f"se_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        scalar_lines.append(f"    let {vname}: {wtype} = {rhs};")
        scalar_exprs[n] = vname
        if n in out_fields:
            store_v = f"select(0.0, 1.0, {vname})" if wtype == "bool" else vname
            scalar_lines.append(
                f"    if (lid == 0u) {{ arena[params.{out_fields[n]} + row] = {store_v}; }}"
            )

    full_epi_lines: list[str] = []
    if full_epi:
        full_epi_lines.extend(
            [
                f"    for (var j: u32 = lid; j < params.reduce_size; j = j + {_WGSL_REDUCE_WG}u) {{",
                (
                    "        let full_idx: u32 = outer_i * params.reduce_size * params.inner_size"
                    " + j * params.inner_size + inner_i;"
                ),
            ]
        )
        fe_exprs: dict[str, str] = dict(scalar_exprs)
        needed_from_pro: set[str] = set()
        for n in full_epi:
            for inp in kernel.node_map[n].inputs:
                if inp in prologue:
                    needed_from_pro.add(inp)
        pro_set = set(prologue)
        stack = list(needed_from_pro)
        while stack:
            cur = stack.pop()
            for inp in kernel.node_map[cur].inputs:
                if inp in pro_set and inp not in needed_from_pro:
                    needed_from_pro.add(inp)
                    stack.append(inp)

        needed_ext: set[str] = set()
        for n in (*[p for p in prologue if p in needed_from_pro], *full_epi):
            for inp in kernel.node_map[n].inputs:
                if inp in ext_full_idx:
                    needed_ext.add(inp)

        for i, op_name in enumerate(ext_ops):
            if op_name in needed_ext:
                read_e = ext_full_idx[op_name][0]
                op_nd = kernel.node_map[op_name]
                vname = f"fe_in_{i}"
                if op_nd.type is not None and op_nd.type.dtype == "bool":
                    full_epi_lines.append(f"        let {vname}: bool = ({read_e} != 0.0);")
                else:
                    full_epi_lines.append(f"        let {vname}: f32 = {read_e};")
                fe_exprs[op_name] = vname

        for idx_p, n in enumerate(prologue):
            if n not in needed_from_pro:
                continue
            nd = kernel.node_map[n]
            rhs = _wgsl_op_expr(nd, fe_exprs)
            vname = f"fep_{idx_p}"
            wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
            full_epi_lines.append(f"        let {vname}: {wtype} = {rhs};")
            fe_exprs[n] = vname

        for idx_n, n in enumerate(full_epi):
            nd = kernel.node_map[n]
            rhs = _wgsl_op_expr(nd, fe_exprs)
            vname = f"fe_{idx_n}"
            wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
            full_epi_lines.append(f"        let {vname}: {wtype} = {rhs};")
            fe_exprs[n] = vname
            if n in out_fields:
                store_v = f"select(0.0, 1.0, {vname})" if wtype == "bool" else vname
                full_epi_lines.append(
                    f"        arena[params.{out_fields[n]} + full_idx] = {store_v};"
                )
        full_epi_lines.append("    }")

    params_struct = _params_struct_wgsl(fields)
    lines = [
        params_struct,
        "",
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;",
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;",
        "@group(0) @binding(2) var<uniform> params: Params;",
        f"var<workgroup> sdata: array<f32, {_WGSL_REDUCE_WG}>;",
        "",
        _WGSL_MATH_HELPERS,
        f"@compute @workgroup_size({_WGSL_REDUCE_WG})",
        "fn main(",
        "    @builtin(workgroup_id) wid: vec3<u32>,",
        "    @builtin(local_invocation_id) lid_vec: vec3<u32>,",
        ") {",
        "    let row: u32 = wid.x;",
        "    let lid: u32 = lid_vec.x;",
        "    let outer_i: u32 = row / params.inner_size;",
        "    let inner_i: u32 = row % params.inner_size;",
        f"    var local_acc: f32 = {init_val};",
        f"    for (var j: u32 = lid; j < params.reduce_size; j = j + {_WGSL_REDUCE_WG}u) {{",
        (
            "        let full_idx: u32 = outer_i * params.reduce_size * params.inner_size"
            " + j * params.inner_size + inner_i;"
        ),
        *pro_lines,
        acc_update,
        "    }",
        "    sdata[lid] = local_acc;",
        "    workgroupBarrier();",
        f"    var stride: u32 = {_WGSL_REDUCE_WG // 2}u;",
        "    loop {",
        "        if (stride == 0u) { break; }",
        "        if (lid < stride) {",
        f"            {tree_combine}",
        "        }",
        "        workgroupBarrier();",
        "        stride = stride >> 1u;",
        "    }",
        "    let reduced_val: f32 = sdata[0u];",
        *scalar_lines,
        *full_epi_lines,
        "}",
    ]
    return "\n".join(lines) + "\n"
