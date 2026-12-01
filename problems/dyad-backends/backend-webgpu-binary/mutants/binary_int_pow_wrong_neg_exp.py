# BUG: _wgsl_binary_expr returns 0 for all negative int64 pow exponents instead of using ipow (breaking base 1 and -1).
# ruff: noqa: F821


def _wgsl_binary_expr(op, dtype):
    t = _WGPU_TYPE[dtype]
    if op == "add":
        return t, "va + vb"
    if op == "sub":
        return t, "va - vb"
    if op == "mul":
        return t, "va * vb"
    if op == "div":
        return t, "safe_div(va, vb)"
    if op == "pow":
        if dtype is dd.float32:
            return t, "safe_pow_f32(va, vb)"
        if dtype is dd.int64:
            return t, "select(ipow(va, vb), 0, vb < 0)"
        return t, "select(1u, va, vb != 0u)"
    if op == "maximum":
        return t, "fmax_nan(va, vb)" if dtype is dd.float32 else "max(va, vb)"
    if op == "minimum":
        return t, "fmin_nan(va, vb)" if dtype is dd.float32 else "min(va, vb)"
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
        sym = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op]
        if dtype is dd.float32:
            if op == "ne":
                cond = "(is_nan_f32(va) || is_nan_f32(vb) || (va != vb))"
            else:
                cond = f"(!is_nan_f32(va) && !is_nan_f32(vb) && (va {sym} vb))"
            return "u32", f"select(0u, 1u, {cond})"
        return "u32", f"select(0u, 1u, va {sym} vb)"
    if op == "logical_and":
        return "u32", "select(0u, 1u, (va != 0u) && (vb != 0u))"
    if op == "logical_or":
        return "u32", "select(0u, 1u, (va != 0u) || (vb != 0u))"
    if op == "logical_xor":
        return "u32", "select(0u, 1u, (va != 0u) != (vb != 0u))"
    if op == "bitwise_and":
        return t, "va & vb"
    if op == "bitwise_or":
        return t, "va | vb"
    if op == "bitwise_xor":
        return t, "va ^ vb"
    raise ValueError(f"unknown binary op: {op!r}")
