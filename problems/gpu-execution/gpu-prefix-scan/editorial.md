## The idea

Blelloch's work-efficient parallel scan computes prefix sums in $O(N)$ total additions and $O(\log N)$ parallel depth using three ideas:

1. **Up-sweep and down-sweep over a binary tree.** A 256-thread workgroup loads 512 elements into shared memory. The up-sweep phase reduces pairs at doubling strides (`offset = 1, 2, ..., 256`) until slot `511` holds the block total. Clearing slot `511` to `0.0` and running the down-sweep phase at halving strides distributes every left-subtree sum to its right sibling, producing the exact exclusive scan in place. Adding each thread's original loaded inputs `val_a` and `val_b` on store converts the same pass into an inclusive scan with zero extra dispatches.
2. **Bank-conflict-free shared-memory padding (`idx + (idx >> 5)`).** At stride `offset = 16`, threads `0..15` access indices `15, 47, 79, ..., 495`, which all equal `15 (mod 32)` and serialize into a 16-way bank conflict. Inserting one padding word after every 32 words shifts thread `t` by `+t`, mapping `(32*t + 15 + t) % 32 = (t + 15) % 32` across 16 distinct banks with 1-way access across all 9 tree levels of a 512-element block.
3. **Hierarchical multi-block composition on GPU.** When `N > 512`, each block writes its pre-clear total `temp[cfo(511)]` into `block_sums[wid.x]`. A second dispatch runs an exclusive Blelloch scan over `block_sums` in GPU memory, and a third dispatch adds `block_offsets[wid.x]` to every element in block `wid.x`. Only the final output buffer is read back (`readbacks == 1`).

## Reference solution (Python)

```python
import numpy as np

from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, get_context, pack_u32

_BLOCK_ELEMS = 512


def conflict_free_index(idx: int) -> int:
    if idx < 0:
        raise ValueError(f"idx must be non-negative, got {idx}")
    return idx + (idx >> 5)


def _scan_gpu_buffer(
    gpu_ctx: WGPUContext,
    src_buf: WGPUBuffer,
    n: int,
    *,
    inclusive: bool,
) -> WGPUBuffer:
    num_blocks = (n + _BLOCK_ELEMS - 1) // _BLOCK_ELEMS
    out_buf = gpu_ctx.alloc((n,), dtype=np.float32)
    sums_buf = gpu_ctx.alloc((num_blocks,), dtype=np.float32)
    try:
        gpu_ctx.dispatch(
            _BLELLOCH_SCAN_WGSL,
            [
                src_buf,
                out_buf,
                sums_buf,
                pack_u32(n, 1 if inclusive else 0, 1 if num_blocks > 1 else 0),
            ],
            workgroups=(num_blocks, 1, 1),
        )
        if num_blocks > 1:
            offsets_buf = _scan_gpu_buffer(gpu_ctx, sums_buf, num_blocks, inclusive=False)
            try:
                gpu_ctx.dispatch(
                    _ADD_OFFSETS_WGSL,
                    [out_buf, offsets_buf, pack_u32(n)],
                    workgroups=(num_blocks, 1, 1),
                )
            finally:
                offsets_buf.free()
    finally:
        sums_buf.free()
    return out_buf
```

## Common mistakes

- **Omitting bank-conflict padding (`return idx`).** Passes numerical tests on GPU, but hits up to 16-way shared-memory bank conflicts on the Blelloch stride analyzer check.
- **Forgetting to clear the root (`temp[cfo(511)] = 0.0`).** Leaves the block total at the root during down-sweep, adding the full block sum to every output element.
- **Returning the exclusive scan from `inclusive_scan_wgsl`.** Drops the current element `x[i]` from every position.
- **Skipping the multi-block offset add pass.** Produces correct results for `N <= 512`, but resets the running sum to `0` at every 512-element boundary when `N > 512`.
- **Reading `block_sums` back to CPU for `np.cumsum`.** Produces accurate numbers, but incurs `readbacks == 2` and fails the single-readback cost check.
- **Computing `np.cumsum` on CPU.** Leaves `dispatches == 0` and fails the GPU dispatch cost check.

## Complexity

`conflict_free_index` runs in $O(1)$ time. Each single-block scan performs $O(N)$ additions in $O(\log N)$ parallel depth using 528 words (2,112 bytes) of shared memory and 1 GPU dispatch. Multi-block scan up to $512^2 = 262{,}144$ elements performs $O(N)$ total work in 3 dispatches and 1 host readback.

## In the wild

Harris, Sengupta, and Owens introduced this conflict-free Blelloch scan in GPU Gems 3 Chapter 39. Modern GPU libraries such as NVIDIA CUB (`DeviceScan`) optimize multi-block scan further into a single-pass decoupled look-back scan (Merrill and Garland, 2016) that avoids writing and re-reading global memory between passes, while keeping the exact same workgroup-level conflict-free scan primitive inside each block.
