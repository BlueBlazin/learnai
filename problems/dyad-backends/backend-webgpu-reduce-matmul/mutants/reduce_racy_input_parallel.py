# BUG: WebGPUDevice.reduce launches one thread per input element writing directly to O[pd], causing data races.
# ruff: noqa: F821


def _wgsl_reduce_source(op, dtype):
    t = _WGPU_TYPE[dtype]
    if op == "add":
        step = "O[pd] = O[pd] + v;"
    elif op == "mul":
        step = "O[pd] = O[pd] * v;"
    elif op == "maximum":
        step = "O[pd] = fmax_nan(O[pd], v);" if dtype is dd.float32 else "O[pd] = max(O[pd], v);"
    elif op == "minimum":
        step = "O[pd] = fmin_nan(O[pd], v);" if dtype is dd.float32 else "O[pd] = min(O[pd], v);"
    elif op == "logical_and":
        step = "O[pd] = select(0u, 1u, (O[pd] != 0u) && (v != 0u));"
    elif op == "logical_or":
        step = "O[pd] = select(0u, 1u, (O[pd] != 0u) || (v != 0u));"
    else:
        raise ValueError(f"unknown reduce op: {op!r}")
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
@group(0) @binding(0) var<storage, read> S: array<{t}>;
@group(0) @binding(1) var<storage, read_write> O: array<{t}>;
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
    {step}
}}
"""


class WebGPUDevice(dd.Device):
    def reduce(self, op, dst, src):
        if 0 in src.shape:
            return
        if len(src.shape) > _MAX_DIMS:
            raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(src.shape)}")
        count = math.prod(src.shape) if src.shape else 1
        meta = _pack_strided_meta(src.shape, (dst, src))
        dtype = src.buffer.dtype
        pipe = self._get_pipeline(
            ("reduce", op, dtype.name), lambda: _wgsl_reduce_source(op, dtype)
        )
        self._dispatch(pipe, (src.buffer,), dst.buffer, meta, count)
