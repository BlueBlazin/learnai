# BUG: _wgsl_where_source passes (A[pa], B[pb], cond) to WGSL select instead of (B[pb], A[pa], cond), swapping true and false branches.
# ruff: noqa: F821


def _wgsl_where_source(dtype):
    t = _WGPU_TYPE[dtype]
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    c_off: u32,
    a_off: u32,
    b_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    c_str: array<u32, 8>,
    a_str: array<u32, 8>,
    b_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> C: array<u32>;
@group(0) @binding(1) var<storage, read> A: array<{t}>;
@group(0) @binding(2) var<storage, read> B: array<{t}>;
@group(0) @binding(3) var<storage, read_write> O: array<{t}>;
@group(0) @binding(4) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var pc = M.c_off;
    var pa = M.a_off;
    var pb = M.b_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        pc += k * M.c_str[d];
        pa += k * M.a_str[d];
        pb += k * M.b_str[d];
    }}
    O[pd] = select(A[pa], B[pb], C[pc] != 0u);
}}
"""
