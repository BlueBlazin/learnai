# BUG: _wgsl_matmul_source assumes contiguous batch strides (n*m, m*p) instead of M.a_s0 and M.b_s0.
# ruff: noqa: F821


def _wgsl_matmul_source(dtype):
    t = _WGPU_TYPE[dtype]
    zero = "0.0" if dtype is dd.float32 else "0"
    return f"""
struct Meta {{
    batches: u32,
    n: u32,
    m: u32,
    p: u32,
    total: u32,
    dst_off: u32,
    a_off: u32,
    b_off: u32,
    dst_s0: u32,
    dst_s1: u32,
    dst_s2: u32,
    a_s0: u32,
    a_s1: u32,
    a_s2: u32,
    b_s0: u32,
    b_s1: u32,
    b_s2: u32,
}};
@group(0) @binding(0) var<storage, read> A: array<{t}>;
@group(0) @binding(1) var<storage, read> B: array<{t}>;
@group(0) @binding(2) var<storage, read_write> O: array<{t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let idx = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (idx >= M.total) {{ return; }}
    let j = idx % M.p;
    let tmp = idx / M.p;
    let row = tmp % M.n;
    let batch = tmp / M.n;
    let a_base = M.a_off + batch * (M.n * M.m) + row * M.a_s1;
    let b_base = M.b_off + batch * (M.m * M.p) + j * M.b_s2;
    var acc: {t} = {zero};
    for (var k: u32 = 0u; k < M.m; k++) {{
        acc += A[a_base + k * M.a_s2] * B[b_base + k * M.b_s1];
    }}
    let d_pos = M.dst_off + batch * M.dst_s0 + row * M.dst_s1 + j * M.dst_s2;
    O[d_pos] = acc;
}}
"""
