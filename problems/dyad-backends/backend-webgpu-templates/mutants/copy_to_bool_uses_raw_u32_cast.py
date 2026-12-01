# BUG: _wgsl_copy_source uses raw u32(v) cast for dd.bool instead of mapping non-zero/NaN values to 1u.
# ruff: noqa: F821


def _wgsl_copy_source(dst_dtype, src_dtype):
    dst_t = _WGPU_TYPE[dst_dtype]
    src_t = _WGPU_TYPE[src_dtype]
    cast_expr = "v" if dst_dtype is src_dtype else f"{dst_t}(v)"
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
@group(0) @binding(0) var<storage, read> S: array<{src_t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{dst_t}>;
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
    O[pd] = {cast_expr};
}}
"""
