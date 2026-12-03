## The idea

Safe softmax requires the row maximum $m$ before summing exponentials so large logits never overflow float32. Milakov and Gimelshein's **online softmax** merges the maximum and denominator passes using an associative binary operator over `(m, d)` pairs:

$$(m_a, d_a) \oplus (m_b, d_b) = \left(\max(m_a, m_b),\; d_a e^{m_a - m} + d_b e^{m_b - m}\right), \qquad m = \max(m_a, m_b).$$

Because $\oplus$ is associative with identity `(-inf, 0.0)`, the entire row-wise reduction parallelizes cleanly inside one 256-thread workgroup per row:

1. **Strided per-thread online sweep:** Thread `tid` visits columns `tid, tid + 256, tid + 512, ...`, keeping only two registers `m_local` and `d_local`. This handles any row length `N` (from `N = 1` up to thousands of columns) without changing shared-memory size or dispatch count.
2. **Single shared-memory tree reduction:** All 256 threads write `(m_local, d_local)` into `var<workgroup>` arrays `smax` and `ssum` (2 KB total) and run `log2(256) = 8` sequential-addressing reduction steps with uniform `workgroupBarrier()` calls. Guarding each term with `if (d_a > 0.0)` and `if (d_b > 0.0)` ensures inactive lanes on short rows (`N < 256`) behave as exact identities and never compute `0.0 * exp(NaN)`.
3. **Normalized write pass:** After the reduction, `smax[0]` and `ssum[0]` hold the exact row maximum and denominator. Every thread loops over its strided columns once more and writes `exp(src[base + col] - row_max) / row_sum`.

The kernel uses **1 dispatch**, **1 readback**, **0 intermediate global buffers**, and only **2 global reads** per input element.

## Reference solution (Python)

```python
import math

import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_u32

_FUSED_SOFTMAX_WGSL = """
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

var<workgroup> smax: array<f32, 256>;
var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= dims.rows) { return; }
    let tid = lid.x;
    let base = row * dims.cols;

    var m_local: f32 = -3.402823466e+38;
    var d_local: f32 = 0.0;
    for (var col: u32 = tid; col < dims.cols; col = col + 256u) {
        let v = src[base + col];
        let m_new = max(m_local, v);
        if (d_local > 0.0) {
            d_local = d_local * exp(m_local - m_new) + exp(v - m_new);
        } else {
            d_local = exp(v - m_new);
        }
        m_local = m_new;
    }

    smax[tid] = m_local;
    ssum[tid] = d_local;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            let m_a = smax[tid];
            let d_a = ssum[tid];
            let m_b = smax[tid + s];
            let d_b = ssum[tid + s];
            let m_new = max(m_a, m_b);
            var d_new: f32 = 0.0;
            if (d_a > 0.0) { d_new = d_new + d_a * exp(m_a - m_new); }
            if (d_b > 0.0) { d_new = d_new + d_b * exp(m_b - m_new); }
            smax[tid] = m_new;
            ssum[tid] = d_new;
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let row_max = smax[0];
    let row_sum = ssum[0];
    for (var col: u32 = tid; col < dims.cols; col = col + 256u) {
        dst[base + col] = exp(src[base + col] - row_max) / row_sum;
    }
}
"""


def online_softmax_merge(m_a: float, d_a: float, m_b: float, d_b: float) -> tuple[float, float]:
    da = float(d_a)
    db = float(d_b)
    if da < 0.0 or db < 0.0:
        raise ValueError("denominators must be non-negative")
    if da == 0.0 and db == 0.0:
        return (float("-inf"), 0.0)
    if da == 0.0:
        return (float(m_b), db)
    if db == 0.0:
        return (float(m_a), da)
    ma, mb = float(m_a), float(m_b)
    m = max(ma, mb)
    return (m, da * math.exp(ma - m) + db * math.exp(mb - m))


def fused_softmax_wgsl(x: np.ndarray, *, ctx: WGPUContext | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError("x must be 2-D")
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.float32)

    gpu_ctx = ctx if ctx is not None else get_context()
    (out,) = gpu_ctx.run_kernel(
        _FUSED_SOFTMAX_WGSL,
        inputs=[arr],
        output_specs=[((rows, cols), np.float32)],
        workgroups=(rows, 1, 1),
        uniforms=pack_u32(rows, cols),
    )
    return out
```

## Common mistakes

- **Skipping max subtraction (`exp(v)` directly).** Works on small logits like `[1, 2, 3]` but overflows `exp(89.0) = inf` and returns `NaN` on logits near `1e4` (or underflows `0.0 / 0.0 = NaN` on `-1e4`).
- **Missing the strided loop over `N > 256`.** Processing only `col = tid` silently truncates rows longer than 256 columns (`N = 257, 513, 2048`).
- **Forgetting to rescale `d_a` by `exp(m_a - m_new)`.** Adding `d_a + d_b` without rescaling leaves denominators on incompatible scales whenever `m_a != m_b`.
- **Using two dispatches with an intermediate global buffer.** Allocates a scratch buffer and runs an extra launch, violating the single-dispatch and zero-scratch cost limits.
- **Launching `@workgroup_size(1, 1, 1)` with a serial loop per row.** Produces exact numbers in 1 dispatch but leaves 255 of 256 threads idle and fails the parallel shared-memory reduction requirement.

## Complexity

`online_softmax_merge` runs in $O(1)$ time. `fused_softmax_wgsl` performs $O(MN)$ total work in $O(\lceil N / 256 \rceil + \log 256)$ depth per row using 2 KB of shared memory per workgroup and zero extra global memory.

## In the wild

Maxim Milakov and Natalia Gimelshein (2018), *"Online normalizer calculation for softmax"* (arXiv:1805.02867), introduced the associative `(m, d)` reduction to cut softmax HBM reads by a third. FlashAttention and FlashAttention-2 extend this exact monoid from scalar denominators to vector output accumulators `(m, l, O)` so attention never materializes the $S \times S$ score matrix.
