# BUG: _wgsl_unary_source uses raw WGSL tanh(v) instead of safe_tanh(v), returning NaN at 100.0 on Metal.
# ruff: noqa: F821


def _wgsl_unary_source(op, dtype):
    in_t = _WGPU_TYPE[dtype]
    out_t = in_t
    if op == "neg":
        expr = "-v"
    elif op == "abs":
        expr = "v" if dtype is dd.bool else "abs(v)"
    elif op == "exp":
        expr = "safe_exp(v)"
    elif op == "log":
        expr = "safe_log(v)"
    elif op == "sqrt":
        expr = "safe_sqrt(v)"
    elif op == "tanh":
        expr = "tanh(v)"
    elif op == "logical_not":
        out_t = "u32"
        if dtype is dd.bool:
            expr = "select(0u, 1u, v == 0u)"
        elif dtype is dd.int64:
            expr = "select(0u, 1u, v == 0)"
        else:
            expr = "select(0u, 1u, !is_nan_f32(v) && (v == 0.0))"
    elif op == "bitwise_not":
        expr = "~v"
    elif op == "isnan":
        out_t = "u32"
        expr = "select(0u, 1u, is_nan_f32(v))" if dtype is dd.float32 else "0u"
    else:
        raise ValueError(f"unknown unary op: {op!r}")
    return f"""{_WGSL_HELPERS}
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    src_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{in_t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{out_t}>;
@group(0) @binding(2) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var ps = M.src_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        ps += k * M.src_str[d];
    }}
    let v = S[ps];
    O[pd] = {expr};
}}
"""
