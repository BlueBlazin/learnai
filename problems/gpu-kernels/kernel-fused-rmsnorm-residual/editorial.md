## The idea

Separating residual addition (`h = x + residual`) from RMSNorm writes `h` to global memory and immediately reads it back in a second launch, moving $(5 M D + D) \cdot 4$ bytes of float32 data. Fusing both into a single workgroup-per-row kernel cuts global traffic to $(4 M D + D) \cdot 4$ bytes and removes a kernel launch:

1. **Forward pass (1 dispatch):** Each 256-thread workgroup owns one row `r = wid.x`. A strided loop over columns `tid, tid + 256, ...` computes `h = x + residual`, stores `h`, and accumulates each thread's partial sum of squares. A sequential-addressing tree reduction in `var<workgroup>` combines all 256 partial sums into `ssum[0]`, computes `rstd = inverseSqrt(ssum[0] / D + eps)`, and a second strided loop writes `y = h * rstd * weight`.
2. **Backward pass (2 dispatches):** Differentiating $y_{r, c} = h_{r, c} \cdot \text{rstd}_r \cdot w_c$ gives
   $$\text{dx}_{r, c} = \text{rstd}_r \left(\text{dy}_{r, c} w_c - \frac{\text{rstd}_r^2}{D}\left(\sum_j \text{dy}_{r, j} w_j h_{r, j}\right) h_{r, c}\right), \qquad \text{dweight}_c = \sum_r \text{dy}_{r, c} h_{r, c} \text{rstd}_r.$$
   Dispatch 1 uses two shared-memory arrays (`sh2` and `sdot`) in one tree-reduction loop to compute `rstd` and `coeff` per row, writing `dx` and per-row partial weight gradients `dw_partial`. Dispatch 2 assigns one thread per column `col = gid.x` to sum `dw_partial[r * D + col]` over all rows `r`, reading `dw_partial` with fully coalesced accesses across adjacent threads.

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUContext, get_context, pack_struct, pack_u32

_FUSED_RMSNORM_FWD_WGSL = """
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> res_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> h_out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.rows) { return; }
    let tid = lid.x;
    let base = row * params.cols;

    var sum_sq: f32 = 0.0;
    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        let h_val = x_in[base + col] + res_in[base + col];
        h_out[base + col] = h_val;
        sum_sq = sum_sq + h_val * h_val;
    }

    ssum[tid] = sum_sq;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) { ssum[tid] = ssum[tid] + ssum[tid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }

    let rstd = inverseSqrt(ssum[0] / f32(params.cols) + params.eps);
    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        y_out[base + col] = h_out[base + col] * rstd * weight[col];
    }
}
"""

_FUSED_RMSNORM_BWD_ROW_WGSL = """
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> dy_in: array<f32>;
@group(0) @binding(1) var<storage, read> h_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> dx_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> dw_partial: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> sh2: array<f32, 256>;
var<workgroup> sdot: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.rows) { return; }
    let tid = lid.x;
    let base = row * params.cols;

    var sum_h2: f32 = 0.0;
    var sum_dot: f32 = 0.0;
    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        let h_val = h_in[base + col];
        let dy_val = dy_in[base + col];
        let w_val = weight[col];
        sum_h2 = sum_h2 + h_val * h_val;
        sum_dot = sum_dot + dy_val * w_val * h_val;
    }

    sh2[tid] = sum_h2;
    sdot[tid] = sum_dot;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            sh2[tid] = sh2[tid] + sh2[tid + s];
            sdot[tid] = sdot[tid] + sdot[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let inv_d = 1.0 / f32(params.cols);
    let rstd = inverseSqrt(sh2[0] * inv_d + params.eps);
    let coeff = (rstd * rstd * inv_d) * sdot[0];

    for (var col: u32 = tid; col < params.cols; col = col + 256u) {
        let h_val = h_in[base + col];
        let dy_val = dy_in[base + col];
        let w_val = weight[col];
        dx_out[base + col] = rstd * (dy_val * w_val - coeff * h_val);
        dw_partial[base + col] = dy_val * h_val * rstd;
    }
}
"""

_REDUCE_DW_COL_WGSL = """
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> dw_partial: array<f32>;
@group(0) @binding(1) var<storage, read_write> dweight: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= dims.cols) { return; }
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < dims.rows; r = r + 1u) {
        acc = acc + dw_partial[r * dims.cols + col];
    }
    dweight[col] = acc;
}
"""
```

## Common mistakes

- **Running residual add and RMSNorm in two separate forward dispatches.** Produces exact numbers but allocates an extra buffer and exceeds the 1-dispatch forward limit.
- **Truncating rows beyond 256 columns.** Checking `if (tid < cols)` instead of using a strided loop fails silently on widths such as `D = 257`, `513`, and `1024`.
- **Omitting the variance-coupling term in `dx`.** Computing `rstd * dy * weight` ignores how `h` shifts `rstd` and disagrees with PyTorch autograd.
- **Forgetting to sum partial weight gradients across rows.** Writing only one row's contribution leaves `dweight` wrong whenever `M > 1`.
- **Double-counting `h` in `rmsnorm_residual_bytes`.** Charging a global read of `h` to the fused kernel reports zero memory savings.
- **Computing results on CPU in NumPy.** Fails the GPU dispatch, shader, and readback checks.

## Complexity

`rmsnorm_residual_bytes` runs in $O(1)$ time. Both forward and backward kernels perform $O(M D)$ total work with $O(\lceil D / 256 \rceil + \log 256)$ depth per row and 1 KB (forward) or 2 KB (backward) of shared memory per workgroup.

## In the wild

Fused residual-add plus RMSNorm is a standard optimization in vLLM, FlashAttention's `dropout_layer_norm`, and Liger-Kernel. Because every Transformer layer runs two of these blocks, eliminating two full-activation HBM trips per layer noticeably improves decode latency and training step time.
