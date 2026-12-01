# BUG: _wgsl_reduce_source initializes acc to 0 instead of loading initial O[pd].
# ruff: noqa: F821


def _wgsl_reduce_source(op, dtype):
    t = _WGPU_TYPE[dtype]
    zero = "0.0" if dtype is dd.float32 else ("0u" if dtype is dd.bool else "0")
    if op == "add":
        step = "acc = acc + v;"
    elif op == "mul":
        step = "acc = acc * v;"
    elif op == "maximum":
        step = "acc = fmax_nan(acc, v);" if dtype is dd.float32 else "acc = max(acc, v);"
    elif op == "minimum":
        step = "acc = fmin_nan(acc, v);" if dtype is dd.float32 else "acc = min(acc, v);"
    elif op == "logical_and":
        step = "acc = select(0u, 1u, (acc != 0u) && (v != 0u));"
    elif op == "logical_or":
        step = "acc = select(0u, 1u, (acc != 0u) || (v != 0u));"
    else:
        raise ValueError(f"unknown reduce op: {op!r}")
    return f"""{_WGSL_HELPERS}
struct Meta {{
    kept_ndim: u32,
    red_ndim: u32,
    out_size: u32,
    red_size: u32,
    dst_off: u32,
    src_off: u32,
    kept_shape: array<u32, 8>,
    kept_dst_str: array<u32, 8>,
    kept_src_str: array<u32, 8>,
    red_shape: array<u32, 8>,
    red_src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{t}>;
@group(0) @binding(2) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.out_size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var ps_base = M.src_off;
    for (var d: i32 = i32(M.kept_ndim) - 1; d >= 0; d--) {{
        let k = rem % M.kept_shape[d];
        rem = rem / M.kept_shape[d];
        pd += k * M.kept_dst_str[d];
        ps_base += k * M.kept_src_str[d];
    }}
    var acc: {t} = {zero};
    for (var r: u32 = 0u; r < M.red_size; r++) {{
        var rrem = r;
        var ps = ps_base;
        for (var d: i32 = i32(M.red_ndim) - 1; d >= 0; d--) {{
            let k = rrem % M.red_shape[d];
            rrem = rrem / M.red_shape[d];
            ps += k * M.red_src_str[d];
        }}
        let v = S[ps];
        {step}
    }}
    O[pd] = acc;
}}
"""
