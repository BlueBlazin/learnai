# BUG: _wgsl_op_expr emits select(true_val, false_val, cond) instead of WGSL's select(false_val, true_val, cond).
# ruff: noqa: F821


def _wgsl_op_expr(node: Node, expr_map: dict[str, str]) -> str:
    op = node.op
    if op == "contiguous":
        return expr_map[node.inputs[0]]
    if op in UNARY_OPS:
        x = expr_map[node.inputs[0]]
        if op == "neg":
            return f"(-({x}))"
        if op == "exp":
            return f"exp({x})"
        if op == "log":
            return f"log({x})"
        if op == "sqrt":
            return f"sqrt({x})"
        if op == "rsqrt":
            return f"forge_rsqrt({x})"
        if op == "silu":
            return f"forge_silu({x})"
        if op == "relu":
            return f"forge_relu({x})"
        if op == "tanh":
            return f"forge_tanh({x})"
    if op in BINARY_OPS:
        a = expr_map[node.inputs[0]]
        b = expr_map[node.inputs[1]]
        if op == "add":
            return f"({a} + {b})"
        if op == "sub":
            return f"({a} - {b})"
        if op == "mul":
            return f"({a} * {b})"
        if op == "div":
            return f"({a} / {b})"
        if op == "pow":
            return f"forge_pow({a}, {b})"
        if op == "gt":
            return f"({a} > {b})"
        if op == "lt":
            return f"({a} < {b})"
        if op == "eq":
            return f"({a} == {b})"
    if op == "where":
        c = expr_map[node.inputs[0]]
        a = expr_map[node.inputs[1]]
        b = expr_map[node.inputs[2]]
        return f"select({a}, {b}, {c})"
    raise GraphError(f"unsupported WGSL elementwise op {op!r}")
