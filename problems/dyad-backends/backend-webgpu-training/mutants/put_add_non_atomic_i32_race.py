# BUG: _wgsl_put_add_source uses non-atomic O[dst_idx] += val on int64 (i32) instead of atomicAdd, causing data races.
# ruff: noqa: F821


def _wgsl_put_add_source(dtype):
    src_t = _WGPU_TYPE[dtype]
    if dtype is dd.int64:
        dst_decl = "array<i32>"
        update = "O[dst_idx] = O[dst_idx] + val;"
    elif dtype is dd.bool:
        dst_decl = "array<atomic<u32>>"
        update = "atomicOr(&O[dst_idx], val);"
    else:
        dst_decl = "array<atomic<u32>>"
        update = """loop {
        let old_bits = atomicLoad(&O[dst_idx]);
        let new_bits = bitcast<u32>(bitcast<f32>(old_bits) + val);
        let res = atomicCompareExchangeWeak(&O[dst_idx], old_bits, new_bits);
        if (res.exchanged) { break; }
    }"""
    return f"""
struct Meta {{
    ndim: u32,
    size: u32,
    pos_off: u32,
    src_off: u32,
    shape: array<u32, 8>,
    pos_str: array<u32, 8>,
    src_str: array<u32, 8>,
}};
@group(0) @binding(0) var<storage, read> P: array<i32>;
@group(0) @binding(1) var<storage, read> S: array<{src_t}>;
@group(0) @binding(2) var<storage, read_write> O: {dst_decl};
@group(0) @binding(3) var<storage, read> M: Meta;

@compute @workgroup_size({_WORKGROUP_SIZE})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * nwg.x * {_WORKGROUP_SIZE}u;
    if (i >= M.size) {{ return; }}
    var rem = i;
    var pp = M.pos_off;
    var ps = M.src_off;
    for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {{
        let k = rem % M.shape[d];
        rem = rem / M.shape[d];
        pp += k * M.pos_str[d];
        ps += k * M.src_str[d];
    }}
    let dst_idx = u32(P[pp]);
    let val = S[ps];
    {update}
}}
"""
