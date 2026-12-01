# BUG: _wgsl_binary_source starts pd, pa, pb at 0u instead of M.dst_off, M.a_off, M.b_off.
# ruff: noqa: F821


def _wgsl_binary_source(op, dtype):
    in_t = _WGPU_TYPE[dtype]
    out_t, expr = _wgsl_binary_expr(op, dtype)
    return f"""{_WGSL_HELPERS}
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    a_off: u32,
    b_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    a_str: array<u32, 8>,
    b_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> A: array<{in_t}>;
@group(0) @binding(1) var<storage, read> B: array<{in_t}>;
@group(0) @binding(2) var<storage, read_write> O: array<{out_t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd: u32 = 0u;
    var pa: u32 = 0u;
    var pb: u32 = 0u;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        pa += k * M.a_str[d];
        pb += k * M.b_str[d];
    }}
    let va = A[pa];
    let vb = B[pb];
    O[pd] = {expr};
}}
"""
