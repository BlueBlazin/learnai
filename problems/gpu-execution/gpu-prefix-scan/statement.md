Implement a bank-conflict-free shared-memory index map (`conflict_free_index`) and WebGPU Blelloch work-efficient exclusive and inclusive prefix sums (`exclusive_scan_wgsl` and `inclusive_scan_wgsl`) supporting both single-block and multi-block 1-D float32 arrays.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def conflict_free_index(idx: int) -> int: ...

def exclusive_scan_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...

def inclusive_scan_wgsl(
    x: np.ndarray,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `conflict_free_index(idx)`

Map a non-negative logical shared-memory 4-byte word index `idx` into a padded 32-bank shared-memory index that inserts one padding word after every 32 words:

$$\text{conflict\_free\_index}(\text{idx}) = \text{idx} + (\text{idx} \gg 5).$$

Raise `ValueError` if `idx < 0`.

### 2. `exclusive_scan_wgsl(x, *, ctx=None)` and `inclusive_scan_wgsl(x, *, ctx=None)`

Given a 1-D float32 array `x` of length `N`, compute its prefix sums on the GPU and return a 1-D float32 array `out` of shape `(N,)`:

$$\text{exclusive}[0] = 0, \quad \text{exclusive}[i] = \sum_{j=0}^{i-1} x[j] \quad (1 \le i < N),$$

$$\text{inclusive}[i] = \sum_{j=0}^{i} x[j] \quad (0 \le i < N).$$

Raise `ValueError` if `x` is not 1-D. When `N == 0`, return an empty float32 array of shape `(0,)` with zero GPU dispatches.

Use a Blelloch work-efficient scan with `@workgroup_size(256, 1, 1)` where each workgroup processes `512` elements (`2` elements per thread) in a conflict-free `var<workgroup> temp: array<f32, 528>` buffer indexed through `cfo(idx) = idx + (idx >> 5u)`:

1. **Load:** Each thread `lid` sets local indices `ai = lid` and `bi = lid + 256u`, loads `val_a` from `src[block_start + ai]` and `val_b` from `src[block_start + bi]` (zero-padding out-of-bounds slots), and stores them into `temp[cfo(ai)]` and `temp[cfo(bi)]`.
2. **Up-sweep (reduce):** Starting at `offset = 1u` and `d = 256u`, double `offset` and halve `d` while `d > 0u`. Active threads (`lid < d`) add `temp[cfo(idx_a)]` into `temp[cfo(idx_b)]` where `idx_a = offset * (2u * lid + 1u) - 1u` and `idx_b = offset * (2u * lid + 2u) - 1u`.
3. **Save block sum and clear root:** After a uniform `workgroupBarrier()`, thread `0` saves `temp[cfo(511u)]` to `block_sums[wid.x]` (when scanning multiple blocks) and sets `temp[cfo(511u)] = 0.0`.
4. **Down-sweep:** Starting at `d = 1u` while `d < 512u`, halve `offset`, execute `workgroupBarrier()`, and for active threads (`lid < d`) compute `ca = cfo(idx_a)` and `cb = cfo(idx_b)` (using the same `idx_a` and `idx_b` formulas) and replace `(temp[ca], temp[cb])` with `(temp[cb], temp[cb] + temp[ca])`, then double `d`.
5. **Store:** After a final `workgroupBarrier()`, write `temp[cfo(ai)]` and `temp[cfo(bi)]` for exclusive scan, or add the original loaded values `val_a` and `val_b` for inclusive scan.

For multi-block arrays (`N > 512`, up to `512 * 512 = 262,144` elements):

1. Run the block Blelloch scan across `num_blocks = ceil(N / 512)` workgroups, recording each block's total sum in a GPU `block_sums` buffer.
2. Run a single-block Blelloch exclusive scan on `block_sums` on the GPU (without reading `block_sums` back to CPU) to obtain `block_offsets`.
3. Dispatch a uniform add pass that adds `block_offsets[wid.x]` to every element in block `wid.x`.

Dispatch all GPU work through the passed `ctx` (falling back to `get_context()` when `ctx is None`).

## Mental model

A naive Hillis-Steele scan performs $O(N \log N)$ additions across $\log_2 N$ steps. The Blelloch scan performs $2(N - 1) = O(N)$ total additions in $2 \log_2 N$ parallel steps by building a reduction tree upward and propagating partial sums downward.

Because tree strides double (`1, 2, 4, 8, 16, ...`), unpadded shared-memory indexing hits the same bank across active threads:

| Blelloch step (`N = 512`) | unpadded bank conflicts | conflicts with `idx + (idx >> 5)` |
|---|---:|---:|
| `offset = 1` (`d = 256`) | 2-way | 1-way (conflict-free) |
| `offset = 4` (`d = 64`) | 8-way | 1-way (conflict-free) |
| `offset = 16` (`d = 16`) | 16-way | 1-way (conflict-free) |

> [!CHECK Why must `temp[cfo(511u)]` be cleared to `0.0` before the down-sweep?]
> The root holds the sum of the entire block. Replacing it with the additive identity `0.0` sends `0.0` down the left branch so element `0` receives `0.0`, while each right child receives the sum of its left sibling subtree.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` gets the active `WGPUContext`.
- `gpu_ctx.upload(arr)`, `gpu_ctx.alloc(shape, dtype=np.float32)`, `gpu_ctx.dispatch(wgsl, bindings, workgroups)`, `buf.read()`, and `buf.free()` keep intermediate `block_sums` and `block_offsets` in GPU memory so only the final output array is read back.
- `pack_u32(n, inclusive, write_sums)` packs a 16-byte-aligned uniform struct.
- Every `workgroupBarrier()` must sit in uniform control flow (outside `if (lid < d)` and `if (lid == 0u)`).

## Example

```python
import numpy as np

conflict_free_index(0)    # 0
conflict_free_index(31)   # 31
conflict_free_index(32)   # 33
conflict_free_index(511)  # 526

x = np.array([3.0, 1.0, 7.0, 0.0, 4.0, 1.0, 6.0, 3.0], dtype=np.float32)
exclusive_scan_wgsl(x)
# array([ 0.,  3.,  4., 11., 11., 15., 16., 22.], dtype=float32)

inclusive_scan_wgsl(x)
# array([ 3.,  4., 11., 11., 15., 16., 22., 25.], dtype=float32)
```

## Constraints

- `conflict_free_index` is verified on CPU with `BankConflictAnalyzer` for `1`-way (zero) bank conflicts across every Blelloch up-sweep and down-sweep step on a `512`-element block.
- Single-block inputs (`1 <= N <= 512`) must finish in **exactly 1 dispatch** and **1 readback**, matching the oracle within `rtol = 1e-4`, `atol = 1e-4`.
- Multi-block inputs (`512 < N <= 4096`) must finish in **at least 2 and at most 3 dispatches** and **exactly 1 readback**, matching the oracle within `rtol = 1e-3`, `atol = 1e-3`.
- Do not bypass the GPU by running `np.cumsum` on CPU or reading block sums back to CPU for scanning.

## Why this matters

Prefix sum is the parallel backbone for stream compaction, radix sort, sparse matrix offset tables (CSR row pointers), and routing token indices into expert buffers in Mixture-of-Experts (MoE) layers. Keeping block-sum composition entirely on the GPU avoids host synchronization stalls and scales work-efficiently to millions of tokens.
