# BUG: emit_elementwise_wgsl omits the idx >= params.numel bounds check, clobbering adjacent arena memory.
# ruff: noqa: F821


def emit_elementwise_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str:
    if offsets is not None:
        for out in kernel.outputs:
            if out not in offsets:
                raise GraphError(f"missing output offset for {out!r}")

    fields: list[str] = ["numel"]
    ext_ops = _ordered_external_operands(kernel)
    expr_map: dict[str, str] = {}
    body: list[str] = []

    for i, op_name in enumerate(ext_ops):
        root = kernel.input_roots[op_name]
        buf = "weights" if root in kernel.weight_inputs else "arena"
        vd = kernel.input_views[op_name]
        mode, axes = _view_axis_plan(vd, kernel.output_shape)
        read_expr = _dynamic_view_wgsl(buf, f"in{i}", mode, len(axes), "idx", fields)
        op_node = kernel.node_map[op_name]
        vname = f"v_in_{i}"
        if op_node.type is not None and op_node.type.dtype == "bool":
            body.append(f"    let {vname}: bool = ({read_expr} != 0.0);")
        else:
            body.append(f"    let {vname}: f32 = {read_expr};")
        expr_map[op_name] = vname

    for n, nd in kernel.node_map.items():
        if nd.op == "const":
            arr = np.asarray(nd.attrs["value"])
            if nd.type is not None and nd.type.dtype == "bool":
                expr_map[n] = "true" if bool(arr.reshape(-1)[0]) else "false"
            else:
                expr_map[n] = _wgsl_f32_literal(float(arr.reshape(-1)[0]))

    for idx_n, n in enumerate(kernel.nodes):
        nd = kernel.node_map[n]
        rhs = _wgsl_op_expr(nd, expr_map)
        vname = f"t_{idx_n}"
        wtype = "bool" if (nd.type is not None and nd.type.dtype == "bool") else "f32"
        body.append(f"    let {vname}: {wtype} = {rhs};")
        expr_map[n] = vname

    for oi, out_name in enumerate(kernel.outputs):
        f_out = f"out{oi}_off"
        fields.append(f_out)
        nd = kernel.node_map[out_name]
        val_expr = expr_map[out_name]
        if nd.type is not None and nd.type.dtype == "bool":
            val_expr = f"select(0.0, 1.0, {val_expr})"
        body.append(f"    arena[params.{f_out} + idx] = {val_expr};")

    params_struct = _params_struct_wgsl(fields)
    lines = [
        params_struct,
        "",
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;",
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;",
        "@group(0) @binding(2) var<uniform> params: Params;",
        "",
        _WGSL_MATH_HELPERS,
        f"@compute @workgroup_size({_WGSL_WORKGROUP_SIZE})",
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {",
        "    let idx: u32 = gid.x;",
        *body,
        "}",
    ]
    return "\n".join(lines) + "\n"
