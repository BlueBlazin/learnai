## The idea

Matrix multiplication has $O(MNK)$ arithmetic operations over only $O(MK + KN + MN)$ input and output elements, giving high potential data reuse. A naive GPU kernel throws that reuse away by streaming global memory on every multiply-accumulate step.

Shared-memory tiling partitions the output matrix $C$ into `16x16` blocks, one per `@workgroup_size(16, 16, 1)` workgroup, and marches along the inner dimension `K` in `ceil(K / 16)` tiles:

1. **Cooperative coalesced loads:** Every thread `(lid.x, lid.y)` loads one element of `A` (`a_buf[row * K + t * 16 + lid.x]`) and one element of `B` (`b_buf[(t * 16 + lid.y) * N + col]`). Because `lid.x` is the innermost index for both addresses, warps issue unit-stride coalesced global reads.
2. **Zero-padded boundary handling:** When `M`, `K`, or `N` is not a multiple of 16, threads outside the matrix write `0.0` into `tile_a` or `tile_b`. Zero padding keeps the 16-step inner dot product branch-free and prevents stale shared-memory data from leaking into trailing tiles.
3. **Two uniform barriers per `K`-tile:** The first `workgroupBarrier()` ensures all 256 threads have finished writing `tile_a` and `tile_b` before any thread reads them. The second `workgroupBarrier()` ensures all threads have finished computing with the current tiles before the next iteration overwrites them. Both sit outside any thread-dependent branch, satisfying WGSL's uniform control flow requirement.
4. **Optional `+1` row stride (`17`):** Padding shared tiles to `16 x 17` eliminates shared-memory bank conflicts while costing only 128 extra bytes.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_TILE = 16

_TILED_GEMM_WGSL = """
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

var<workgroup> tile_a: array<f32, 272>;
var<workgroup> tile_b: array<f32, 272>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.y * 16u + lid.y;
    let col = wid.x * 16u + lid.x;
    let lidx = lid.y * 17u + lid.x;
    let row_off = lid.y * 17u;

    var acc: f32 = 0.0;
    let num_tiles = (dims.k + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;

        var va: f32 = 0.0;
        if (row < dims.m && a_col < dims.k) {
            va = a_buf[row * dims.k + a_col];
        }
        var vb: f32 = 0.0;
        if (b_row < dims.k && col < dims.n) {
            vb = b_buf[b_row * dims.n + col];
        }
        tile_a[lidx] = va;
        tile_b[lidx] = vb;

        workgroupBarrier();

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = fma(tile_a[row_off + i], tile_b[i * 17u + lid.x], acc);
        }

        workgroupBarrier();
    }

    if (row < dims.m && col < dims.n) {
        c_buf[row * dims.n + col] = acc;
    }
}
"""


def tiled_gemm_grid(m: int, n: int, tile: int = 16) -> tuple[int, int, int]:
    if m < 0 or n < 0:
        raise ValueError(f"matrix dimensions must be non-negative, got m={m}, n={n}")
    if tile <= 0:
        raise ValueError(f"tile must be positive, got {tile}")
    if m == 0 or n == 0:
        return (0, 0, 1)
    return ((n + tile - 1) // tile, (m + tile - 1) // tile, 1)


def tiled_gemm_wgsl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray:
    arr_a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    arr_b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError("a and b must be 2-D")
    m, k_a = arr_a.shape
    k_b, n = arr_b.shape
    if k_a != k_b:
        raise ValueError("inner dimensions must match")
    if m == 0 or n == 0:
        return np.empty((m, n), dtype=np.float32)
    if k_a == 0:
        return np.zeros((m, n), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    wg = tiled_gemm_grid(m, n, tile=_TILE)
    (out,) = gpu_ctx.run_kernel(
        _TILED_GEMM_WGSL,
        inputs=[arr_a, arr_b],
        output_specs=[((m, n), np.float32)],
        workgroups=wg,
        uniforms=pack_u32(m, k_a, n),
    )
    return out
```

## Common mistakes

- **Omitting `else { tile = 0.0; }` on out-of-bounds loads.** Stale values from tile `t - 1` stay in shared memory on the last `K`-tile when `K` is not a multiple of 16, passing on `(16, 16, 16)` and `(256, 256, 256)` while corrupting `(17, 23, 35)`.
- **Using floor division `dims.k / 16u` for `num_tiles`.** Drops the trailing `K % 16` elements whenever `K` is not divisible by 16.
- **Swapping grid axes `(ceil(M / 16), ceil(N / 16), 1)`.** Works on square matrices but truncates columns or launches extra rows on rectangular matrices like `(65, 129)`.
- **Early return `if (row >= dims.m || col >= dims.n) { return; }` before the `t` loop.** Causes a WGSL static uniformity error because `workgroupBarrier()` becomes unreachable for edge threads, and prevents edge threads from cooperatively loading valid elements of `tile_a` or `tile_b` needed by in-bounds neighbors.
- **Skipping shared memory (naive global GEMM).** Fails the `var<workgroup>` and `workgroupBarrier()` requirement and leaves 16x global memory reuse on the table.
- **Under-parallelizing inside the workgroup.** Computing multiple rows with only `lid.y == 0` satisfies structural and numeric checks but runs more than 4x slower than the fully parallel `16x16` kernel.

## Complexity

`tiled_gemm_grid` runs in $O(1)$ time. `tiled_gemm_wgsl` performs $2MNK$ FLOPs across one GPU dispatch using $O(T^2)$ shared memory per workgroup (2,176 bytes for two `+1`-padded `16x16` float32 tiles) and reduces global memory loads from $2MNK$ floats to $\frac{1}{8}MNK$ floats.

## In the wild

Shared-memory tiled GEMM is the starting point of NVIDIA's CUDA C++ Programming Guide matrix multiplication chapter and Simon Boehm's *"How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance"* (Kernel 3). The next problem (`kernel-register-gemm`) layers 2-D thread coarsening and `vec4` register blocking on top of this shared-memory tile loop to cut shared-memory bandwidth by another 4x.
