## The idea

GPU performance reasoning begins with three closed-form hardware models:

1. **Grid geometry (`grid_dims`).** A grid must launch enough workgroups along each axis to cover every element, so each dimension rounds up with `(d + b - 1) // b`. Because `(0 + b - 1) // b == 0` for positive `b`, zero-sized axes produce zero workgroups cleanly without special-casing.
2. **SM occupancy (`compute_occupancy`).** An SM partitions its fixed warp slots, block table, 32-bit register file, and shared memory among resident blocks. Hardware schedules and allocates registers in full warps (`warps_per_block = ceil(threads_per_block / warp_size)`), so launching 40 threads reserves 64 threads' worth of registers. Taking the minimum across all four caps gives `active_blocks`, and `active_blocks * warps_per_block / max_warps_per_sm` gives occupancy. Guarding the `"registers"` and `"shared_memory"` tie-breaks with `regs_per_thread > 0` and `smem_bytes > 0` prevents an unused resource's sentinel value (`max_blocks_per_sm`) from falsely claiming to be the limiter.
3. **Roofline bound (`roofline_attainable`).** Following Williams, Waterman, and Patterson (2009), a kernel cannot exceed either the hardware's peak compute ceiling `peak_flops` or the memory ceiling `arithmetic_intensity * peak_bw`. The intersection of those two ceilings is the ridge point `peak_flops / peak_bw`. Kernels below the ridge point are memory-bound; kernels at or above it are compute-bound.

## Reference solution (Python)

```python
import math
from collections.abc import Sequence

from learnai.kit.gpumodel import GPUSpec


def grid_dims(shape: Sequence[int], block: Sequence[int]) -> tuple[int, ...]:
    shape_t = tuple(int(d) for d in shape)
    block_t = tuple(int(b) for b in block)
    if not shape_t or len(shape_t) != len(block_t):
        raise ValueError("shape and block must be non-empty sequences of equal length")
    if any(d < 0 for d in shape_t):
        raise ValueError(f"shape dimensions must be non-negative, got {shape_t}")
    if any(b <= 0 for b in block_t):
        raise ValueError(f"block dimensions must be positive, got {block_t}")
    return tuple((d + b - 1) // b for d, b in zip(shape_t, block_t, strict=True))


def compute_occupancy(
    spec: GPUSpec,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes: int = 0,
) -> dict[str, int | float | str]:
    if threads_per_block <= 0 or threads_per_block > spec.max_threads_per_block:
        raise ValueError(f"threads_per_block out of range: {threads_per_block}")
    if regs_per_thread < 0 or regs_per_thread > spec.max_regs_per_thread:
        raise ValueError(f"regs_per_thread out of range: {regs_per_thread}")
    if smem_bytes < 0:
        raise ValueError(f"smem_bytes must be non-negative, got {smem_bytes}")

    warps_per_block = math.ceil(threads_per_block / spec.warp_size)
    blocks_by_warps = spec.max_warps_per_sm // warps_per_block
    blocks_by_regs = (
        spec.regs_per_sm // (warps_per_block * spec.warp_size * regs_per_thread)
        if regs_per_thread > 0
        else spec.max_blocks_per_sm
    )
    blocks_by_smem = (
        spec.smem_per_sm_bytes // smem_bytes if smem_bytes > 0 else spec.max_blocks_per_sm
    )
    active_blocks = min(
        spec.max_blocks_per_sm, blocks_by_warps, blocks_by_regs, blocks_by_smem
    )
    active_warps = active_blocks * warps_per_block
    occupancy = active_warps / spec.max_warps_per_sm

    if active_blocks == blocks_by_warps:
        limiter = "warps"
    elif regs_per_thread > 0 and active_blocks == blocks_by_regs:
        limiter = "registers"
    elif smem_bytes > 0 and active_blocks == blocks_by_smem:
        limiter = "shared_memory"
    else:
        limiter = "blocks"

    return {
        "warps_per_block": warps_per_block,
        "blocks_by_warps": blocks_by_warps,
        "blocks_by_regs": blocks_by_regs,
        "blocks_by_smem": blocks_by_smem,
        "active_blocks": active_blocks,
        "active_warps": active_warps,
        "occupancy": occupancy,
        "limiter": limiter,
    }


def roofline_attainable(
    flops: float,
    bytes_moved: float,
    peak_flops: float,
    peak_bw: float,
) -> dict[str, float | str]:
    if flops < 0 or bytes_moved <= 0 or peak_flops <= 0 or peak_bw <= 0:
        raise ValueError("invalid roofline input")
    ai = float(flops) / float(bytes_moved)
    ridge = float(peak_flops) / float(peak_bw)
    attainable = min(float(peak_flops), ai * float(peak_bw))
    bound = "memory" if ai < ridge else "compute"
    return {
        "arithmetic_intensity": ai,
        "ridge_point": ridge,
        "attainable_flops_per_s": attainable,
        "bound": bound,
    }
```

## Common mistakes

- **Floor division in `grid_dims`.** Using `d // b` instead of `(d + b - 1) // b` silently drops trailing elements whenever `shape` is not an exact multiple of `block`.
- **Charging registers by `threads_per_block` instead of full warps.** For a non-multiple-of-32 block such as 40 threads, multiplying `40 * regs_per_thread` undercounts register usage and overestimates `blocks_by_regs`.
- **Omitting `spec.max_blocks_per_sm`.** For 32-thread blocks, `blocks_by_warps` is 64, which exceeds the hardware 32-block limit per SM.
- **Misreporting `"shared_memory"` or `"registers"` when unused.** Setting `blocks_by_smem = spec.max_blocks_per_sm` when `smem_bytes == 0` causes a tie with the block-count limit; checking `smem_bytes > 0` avoids blaming shared memory when none was requested.
- **Uncapped roofline throughput.** Returning `ai * peak_bw` without `min(peak_flops, ...)` predicts impossible throughput above peak compute for compute-bound workloads.
- **Calling `OccupancyModel` or `RooflineModel` directly.** The kit reference models are forbidden in this problem so you implement the rules yourself.

## Complexity

`grid_dims` runs in $O(\text{rank})$ time and memory. `compute_occupancy` and `roofline_attainable` run in $O(1)$ time and memory.

## In the wild

NVIDIA's `cudaOccupancyMaxActiveBlocksPerMultiprocessor` runtime API and the Nsight Compute Occupancy Calculator evaluate these exact resource caps (plus architecture-specific register allocation alignment per warp). On an NVIDIA H100 SXM, the dense TF32 Tensor Core ridge point is roughly $495 / 3.35 \approx 148$ FLOP/byte, and the FP16/BF16 Tensor Core ridge point approaches 295 FLOP/byte, which is why modern ML compilers focus aggressively on operator fusion and tiled GEMM/FlashAttention kernels to push arithmetic intensity past the memory roof.
