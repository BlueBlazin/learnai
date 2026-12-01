# BUG: _wgsl_take_source ignores M.pos_off and reads positions starting at index 0.
# ruff: noqa: F821


def _wgsl_take_source(dtype):
    t = _WGPU_TYPE[dtype]
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    dst_off: u32,
    pos_off: u32,
    shape: array<u32, 8>,
    dst_str: array<u32, 8>,
    pos_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> S: array<{t}>;
@group(0) @binding(1) var<storage, read> P: array<i32>;
@group(0) @binding(2) var<storage, read_write> O: array<{t}>;
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pd = M.dst_off;
    var pp: u32 = 0u;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pd += k * M.dst_str[d];
        pp += k * M.pos_str[d];
    }}
    O[pd] = S[u32(P[pp])];
}}
"""
