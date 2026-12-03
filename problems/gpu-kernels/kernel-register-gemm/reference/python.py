from __future__ import annotations

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_BM = 64
_BN = 64

# Fast path when K and N are multiples of 4: 128-bit vec4<f32> global loads/stores + 4x4 outer product.
_REG_GEMM_VEC4_WGSL = """
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> a_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c_buf: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> dims: Dims;

var<workgroup> tile_a: array<vec4<f32>, 256>;
var<workgroup> tile_b: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 16u + lid.x;
    let block_row = wid.y * 64u;
    let block_col4 = wid.x * 16u;
    let k4_total = dims.k / 4u;
    let n4_total = dims.n / 4u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    let a_row_l = tid / 4u;
    let a_col4_l = tid % 4u;
    let b_row_l = tid / 16u;
    let b_col4_l = tid % 16u;

    let num_tiles = (dims.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let gr_a = block_row + a_row_l;
        let gc4_a = t * 4u + a_col4_l;
        if (gr_a < dims.m && gc4_a < k4_total) {
            tile_a[a_row_l * 4u + a_col4_l] = a_buf[gr_a * k4_total + gc4_a];
        } else {
            tile_a[a_row_l * 4u + a_col4_l] = vec4<f32>(0.0);
        }

        let gr_b = t * 16u + b_row_l;
        let gc4_b = block_col4 + b_col4_l;
        if (gr_b < dims.k && gc4_b < n4_total) {
            tile_b[b_row_l * 16u + b_col4_l] = b_buf[gr_b * n4_total + gc4_b];
        } else {
            tile_b[b_row_l * 16u + b_col4_l] = vec4<f32>(0.0);
        }

        workgroupBarrier();

        let tr = lid.y * 4u;
        let tc4 = lid.x;
        for (var k4: u32 = 0u; k4 < 4u; k4 = k4 + 1u) {
            let a0 = tile_a[(tr + 0u) * 4u + k4];
            let a1 = tile_a[(tr + 1u) * 4u + k4];
            let a2 = tile_a[(tr + 2u) * 4u + k4];
            let a3 = tile_a[(tr + 3u) * 4u + k4];
            let kb = k4 * 4u;
            let b0 = tile_b[(kb + 0u) * 16u + tc4];
            let b1 = tile_b[(kb + 1u) * 16u + tc4];
            let b2 = tile_b[(kb + 2u) * 16u + tc4];
            let b3 = tile_b[(kb + 3u) * 16u + tc4];

            c0 = fma(vec4<f32>(a0.x), b0, c0);
            c0 = fma(vec4<f32>(a0.y), b1, c0);
            c0 = fma(vec4<f32>(a0.z), b2, c0);
            c0 = fma(vec4<f32>(a0.w), b3, c0);

            c1 = fma(vec4<f32>(a1.x), b0, c1);
            c1 = fma(vec4<f32>(a1.y), b1, c1);
            c1 = fma(vec4<f32>(a1.z), b2, c1);
            c1 = fma(vec4<f32>(a1.w), b3, c1);

            c2 = fma(vec4<f32>(a2.x), b0, c2);
            c2 = fma(vec4<f32>(a2.y), b1, c2);
            c2 = fma(vec4<f32>(a2.z), b2, c2);
            c2 = fma(vec4<f32>(a2.w), b3, c2);

            c3 = fma(vec4<f32>(a3.x), b0, c3);
            c3 = fma(vec4<f32>(a3.y), b1, c3);
            c3 = fma(vec4<f32>(a3.z), b2, c3);
            c3 = fma(vec4<f32>(a3.w), b3, c3);
        }

        workgroupBarrier();
    }

    let out_r = block_row + lid.y * 4u;
    let out_c4 = block_col4 + lid.x;
    if (out_c4 < n4_total) {
        if (out_r + 0u < dims.m) { c_buf[(out_r + 0u) * n4_total + out_c4] = c0; }
        if (out_r + 1u < dims.m) { c_buf[(out_r + 1u) * n4_total + out_c4] = c1; }
        if (out_r + 2u < dims.m) { c_buf[(out_r + 2u) * n4_total + out_c4] = c2; }
        if (out_r + 3u < dims.m) { c_buf[(out_r + 3u) * n4_total + out_c4] = c3; }
    }
}
"""

# General path for arbitrary unaligned (M, K, N): same 64x64x16 block and 4x4 vec4<f32> registers.
_REG_GEMM_GENERAL_WGSL = """
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> a_buf: array<f32>;
@group(0) @binding(1) var<storage, read> b_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_buf: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

var<workgroup> tile_a: array<f32, 1024>;
var<workgroup> tile_b: array<f32, 1024>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 16u + lid.x;
    let block_row = wid.y * 64u;
    let block_col = wid.x * 64u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    let a_row_l = tid / 4u;
    let a_col_l = (tid % 4u) * 4u;
    let b_row_l = tid / 16u;
    let b_col_l = (tid % 16u) * 4u;

    let num_tiles = (dims.k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k0 = t * 16u;
        let gr_a = block_row + a_row_l;
        let base_a = a_row_l * 16u + a_col_l;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let gc_a = k0 + a_col_l + j;
            if (gr_a < dims.m && gc_a < dims.k) {
                tile_a[base_a + j] = a_buf[gr_a * dims.k + gc_a];
            } else {
                tile_a[base_a + j] = 0.0;
            }
        }

        let gr_b = k0 + b_row_l;
        let base_b = b_row_l * 64u + b_col_l;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let gc_b = block_col + b_col_l + j;
            if (gr_b < dims.k && gc_b < dims.n) {
                tile_b[base_b + j] = b_buf[gr_b * dims.n + gc_b];
            } else {
                tile_b[base_b + j] = 0.0;
            }
        }

        workgroupBarrier();

        let tr = lid.y * 4u;
        let tc = lid.x * 4u;
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let b_off = k * 64u + tc;
            let bv = vec4<f32>(
                tile_b[b_off],
                tile_b[b_off + 1u],
                tile_b[b_off + 2u],
                tile_b[b_off + 3u],
            );
            let a0 = tile_a[(tr + 0u) * 16u + k];
            let a1 = tile_a[(tr + 1u) * 16u + k];
            let a2 = tile_a[(tr + 2u) * 16u + k];
            let a3 = tile_a[(tr + 3u) * 16u + k];
            c0 = fma(vec4<f32>(a0), bv, c0);
            c1 = fma(vec4<f32>(a1), bv, c1);
            c2 = fma(vec4<f32>(a2), bv, c2);
            c3 = fma(vec4<f32>(a3), bv, c3);
        }

        workgroupBarrier();
    }

    let out_r = block_row + lid.y * 4u;
    let out_c = block_col + lid.x * 4u;
    var rows = array<vec4<f32>, 4>(c0, c1, c2, c3);
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let r = out_r + i;
        if (r < dims.m) {
            let v = rows[i];
            if (out_c + 0u < dims.n) { c_buf[r * dims.n + out_c + 0u] = v.x; }
            if (out_c + 1u < dims.n) { c_buf[r * dims.n + out_c + 1u] = v.y; }
            if (out_c + 2u < dims.n) { c_buf[r * dims.n + out_c + 2u] = v.z; }
            if (out_c + 3u < dims.n) { c_buf[r * dims.n + out_c + 3u] = v.w; }
        }
    }
}
"""


def reg_gemm_grid(m: int, n: int, bm: int = 64, bn: int = 64) -> tuple[int, int, int]:
    """Return the 2-D WebGPU workgroup grid ``(wg_x, wg_y, 1)`` for ``(bm, bn)`` output tiles."""
    if m < 0 or n < 0:
        raise ValueError(f"matrix dimensions must be non-negative, got m={m}, n={n}")
    if bm <= 0 or bn <= 0:
        raise ValueError(f"block tile dimensions must be positive, got bm={bm}, bn={bn}")
    if m == 0 or n == 0:
        return (0, 0, 1)
    wg_x = (n + bn - 1) // bn
    wg_y = (m + bm - 1) // bm
    return (int(wg_x), int(wg_y), 1)


def register_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    """Compute ``C = A @ B`` on GPU using a ``64x64x16`` 2-D ``4x4`` register-blocked WGSL kernel."""
    arr_a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    arr_b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(f"a and b must be 2-D, got shapes {arr_a.shape} and {arr_b.shape}")
    m, k_a = arr_a.shape
    k_b, n = arr_b.shape
    if k_a != k_b:
        raise ValueError(f"inner dimensions must match, got {arr_a.shape} and {arr_b.shape}")
    if m == 0 or n == 0:
        return np.empty((m, n), dtype=np.float32)
    if k_a == 0:
        return np.zeros((m, n), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    wg = reg_gemm_grid(m, n, bm=_BM, bn=_BN)
    wgsl = _REG_GEMM_VEC4_WGSL if (k_a % 4 == 0 and n % 4 == 0) else _REG_GEMM_GENERAL_WGSL
    (out,) = gpu_ctx.run_kernel(
        wgsl,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
