Implement the associative online softmax merge operator (`online_softmax_merge`) and a single-dispatch WGSL online row-softmax kernel (`fused_softmax_wgsl`). Fusing the maximum and denominator reductions into one shared-memory pass eliminates intermediate global buffers and handles arbitrary row lengths and extreme logits without overflow.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def online_softmax_merge(
    m_a: float,
    d_a: float,
    m_b: float,
    d_b: float,
) -> tuple[float, float]: ...

def fused_softmax_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `online_softmax_merge(m_a, d_a, m_b, d_b)`

An online softmax summary `(m, d)` represents a subset of logits with maximum $m$ and rescaled exponential sum $d = \sum_j e^{x_j - m} \ge 0$. The empty subset has identity `(-inf, 0.0)`. Given two summaries `(m_a, d_a)` and `(m_b, d_b)`, return their merged summary `(m, d)`:

$$m = \max(m_a, m_b), \qquad d = d_a \, e^{m_a - m} + d_b \, e^{m_b - m}.$$

- Raise `ValueError` if `d_a < 0` or `d_b < 0`.
- If `d_a == 0` and `d_b == 0`, return `(float("-inf"), 0.0)` without computing `-inf - (-inf)`.
- If `d_a == 0`, return `(float(m_b), float(d_b))`; if `d_b == 0`, return `(float(m_a), float(d_a))`.

### 2. `fused_softmax_wgsl(x, *, ctx=None)`

Compute row-wise softmax along axis 1 on a 2-D float32 matrix `x` of shape `(M, N)`, returning a C-contiguous float32 array of shape `(M, N)`:

$$\text{softmax}(x)_{r, c} = \frac{\exp(x_{r, c} - m_r)}{\sum_{j=0}^{N-1} \exp(x_{r, j} - m_r)}, \qquad m_r = \max_{0 \le j < N} x_{r, j}.$$

Use a single fused WGSL compute shader with one workgroup per row:

- Launch `workgroups = (M, 1, 1)` with a multi-thread workgroup (such as `@workgroup_size(256, 1, 1)`).
- Handle arbitrary row lengths `N` (both `N < 256` and `N > 256`) using a strided per-thread loop `col = tid; col < N; col += WORKGROUP_SIZE` to accumulate each thread's local online summary `(m_local, d_local)`.
- Store `(m_local, d_local)` into `var<workgroup>` shared memory and run a sequential-addressing tree reduction with uniform `workgroupBarrier()` calls to merge all threads into `(row_max, row_sum)` at index `0`.
- Write `exp(src[row * N + col] - row_max) / row_sum` in a final strided loop over the row.

Validation and edge behavior:

- Raise `ValueError` if `x` is not 2-D.
- If `M == 0` or `N == 0`, return an empty float32 array of shape `(M, N)` with zero GPU dispatches.
- Dispatch through `ctx` (falling back to `get_context()` when `ctx is None`) using **exactly 1 GPU dispatch**, **1 readback**, and **zero intermediate global buffers** (at most 2 allocated GPU storage buffers: input and output).

## Mental model

Naive safe softmax runs three separate passes over global memory: pass 1 finds the row maximum, pass 2 sums `exp(x - m)`, and pass 3 normalizes. If split across multiple kernels, those passes also allocate intermediate global scratch buffers for row maxes and sums.

Online softmax tracks `(m, d)` in one sweep over the row. Because the merge operator `online_softmax_merge` is associative and has identity `(-inf, 0.0)`, each thread reduces its own strided slice of the row into one `(m_local, d_local)` pair, and a single shared-memory tree reduction combines all 256 pairs into the exact row maximum and denominator before the final normalization write.

| approach | global reads of `x` | GPU dispatches | intermediate global buffers |
|---|---:|---:|---:|
| Unfused 3-pass softmax | `3` | `3` | `2` (row max + row sum) |
| Two-pass fused safe softmax | `3` | `1` | `0` |
| Fused online softmax | `2` | `1` | `0` |

> [!WARNING]
> In IEEE-754 float32, `exp(89.0)` overflows to `inf`, so logits like `1e4` produce `NaN` unless the row maximum is subtracted first. Also guard inactive threads (`d == 0.0`) during the tree merge so `0.0 * exp(-inf - (-inf))` never produces `NaN` on short rows (`N < 256`) or uniform `-1e4` rows.

> [!CHECK What happens on a row of length `N = 7` with `@workgroup_size(256, 1, 1)` for threads `tid = 7..255`?]
> Their strided loop executes zero iterations, so they store `d_local = 0.0` into shared memory. Guarding rescaling with `if (d_b > 0.0)` makes those lanes act as the exact identity element during the tree merge.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `pack_u32(rows, cols)` packs a 16-byte-aligned uniform buffer matching `struct Dims { rows: u32, cols: u32, _pad0: u32, _pad1: u32 };`.
- `gpu_ctx.run_kernel(wgsl, inputs=[arr], output_specs=[((rows, cols), np.float32)], workgroups=(rows, 1, 1), uniforms=pack_u32(rows, cols))` allocates exactly 2 storage buffers (input `src` and output `dst`), binds `uniforms` as a uniform buffer, dispatches once, reads back `dst`, and frees temporary buffers.
- Initialize `var m_local: f32 = -3.402823466e+38;` (minimum finite `f32`) and `var d_local: f32 = 0.0;` in WGSL because WGSL does not provide an `-inf` literal.

## Example

```python
import numpy as np

online_softmax_merge(1.0, 1.0, 3.0, 1.0)
# (3.0, 1.1353352832366128)  ->  m = 3.0, d = 1.0 * exp(-2.0) + 1.0

online_softmax_merge(10000.0, 2.0, 10001.0, 1.0)
# (10001.0, 1.7357588823428847)  ->  m = 10001.0, d = 2.0 * exp(-1.0) + 1.0

online_softmax_merge(float("-inf"), 0.0, -5000.0, 1.0)
# (-5000.0, 1.0)

x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
fused_softmax_wgsl(x)
# array([[0.09003057, 0.24472848, 0.66524094],
#        [0.09003057, 0.24472848, 0.66524094]], dtype=float32)
```

## Constraints

- `online_softmax_merge` is verified on CPU for accuracy, associativity, identity handling, extreme magnitudes (`+-1e4`), and `ValueError` on negative denominators.
- `fused_softmax_wgsl` runs on WebGPU (`requires = "webgpu"`), must match `torch.softmax(x, dim=-1)` to `rtol = 1e-5` and `atol = 1e-5` across row lengths `N` from `1` to `2048` and extreme logits (`+-1e4` and uniform `-1e4` rows).
- Every non-empty call must use **exactly 1 GPU dispatch**, **1 readback**, **at most 2 allocated storage buffers** (zero intermediate global buffers, `bytes_allocated <= 2 * x.nbytes`), `var<workgroup>`, `workgroupBarrier()`, and workgroup size `> 1`.

## Why this matters

Softmax sits on the critical path of every attention layer and vocabulary classification head. Fusing the max reduction, sum reduction, and normalization into a single workgroup pass with online rescaling cuts global memory traffic by 33% and introduces the exact associative `(m, d)` monoid used inside FlashAttention-2 (`kernel-flash-attention`).
