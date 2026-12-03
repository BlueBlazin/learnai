Implement three core GPU execution calculations: launch grid dimensions (`grid_dims`), Streaming Multiprocessor occupancy (`compute_occupancy`), and the roofline performance bound (`roofline_attainable`). Together these functions predict how a kernel maps onto hardware resources and whether memory bandwidth or compute throughput limits its speed.

## Specification

```python
from collections.abc import Sequence
from learnai.kit.gpumodel import GPUSpec

def grid_dims(shape: Sequence[int], block: Sequence[int]) -> tuple[int, ...]: ...

def compute_occupancy(
    spec: GPUSpec,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes: int = 0,
) -> dict[str, int | float | str]: ...

def roofline_attainable(
    flops: float,
    bytes_moved: float,
    peak_flops: float,
    peak_bw: float,
) -> dict[str, float | str]: ...
```

### 1. `grid_dims(shape, block)`

Given a non-empty sequence of non-negative problem sizes `shape` and a sequence of positive workgroup sizes `block` of the same length, return a tuple of integer workgroup counts where each axis uses integer ceiling division:

$$\text{grid}_i = \left\lceil \frac{\text{shape}_i}{\text{block}_i} \right\rceil = \frac{\text{shape}_i + \text{block}_i - 1}{\text{block}_i}.$$

A dimension of `0` yields `0` workgroups along that axis. Raise `ValueError` if either sequence is empty, their lengths differ, any `shape` value is negative, or any `block` value is less than or equal to zero.

### 2. `compute_occupancy(spec, threads_per_block, regs_per_thread, smem_bytes=0)`

`spec` is a `GPUSpec` dataclass describing one Streaming Multiprocessor (SM) with attributes `warp_size`, `max_warps_per_sm`, `max_threads_per_block`, `max_blocks_per_sm`, `regs_per_sm`, `max_regs_per_thread`, and `smem_per_sm_bytes`.

Validate the arguments and raise `ValueError` if `threads_per_block` is outside `[1, spec.max_threads_per_block]`, `regs_per_thread` is outside `[0, spec.max_regs_per_thread]`, or `smem_bytes < 0`.

Compute the resource caps per SM:

1. **Warps per block:** threads always execute in full warps, so `warps_per_block = ceil(threads_per_block / spec.warp_size)`.
2. **Warp limit:** `blocks_by_warps = spec.max_warps_per_sm // warps_per_block`.
3. **Register limit:** hardware allocates registers at full-warp granularity, so one block consumes `warps_per_block * spec.warp_size * regs_per_thread` registers. When `regs_per_thread > 0`, `blocks_by_regs = spec.regs_per_sm // (warps_per_block * spec.warp_size * regs_per_thread)`. When `regs_per_thread == 0`, set `blocks_by_regs = spec.max_blocks_per_sm`.
4. **Shared memory limit:** when `smem_bytes > 0`, `blocks_by_smem = spec.smem_per_sm_bytes // smem_bytes`. When `smem_bytes == 0`, set `blocks_by_smem = spec.max_blocks_per_sm`.
5. **Active blocks and occupancy:**
   - `active_blocks = min(spec.max_blocks_per_sm, blocks_by_warps, blocks_by_regs, blocks_by_smem)`
   - `active_warps = active_blocks * warps_per_block`
   - `occupancy = active_warps / spec.max_warps_per_sm`
6. **Limiting resource (`limiter`):** choose the first matching condition in this exact tie-breaking order:
   - `"warps"` if `active_blocks == blocks_by_warps`
   - `"registers"` if `regs_per_thread > 0` and `active_blocks == blocks_by_regs`
   - `"shared_memory"` if `smem_bytes > 0` and `active_blocks == blocks_by_smem`
   - `"blocks"` otherwise

Return a dictionary containing all eight keys: `"warps_per_block"`, `"blocks_by_warps"`, `"blocks_by_regs"`, `"blocks_by_smem"`, `"active_blocks"`, `"active_warps"`, `"occupancy"`, and `"limiter"`.

### 3. `roofline_attainable(flops, bytes_moved, peak_flops, peak_bw)`

Model the Williams-Waterman-Patterson roofline bound given total floating-point operations `flops` ($\ge 0$), total global memory traffic `bytes_moved` ($> 0$), peak compute throughput `peak_flops` in FLOP/s ($> 0$), and peak memory bandwidth `peak_bw` in bytes/s ($> 0$). Raise `ValueError` if any range check fails.

Compute:

$$I = \frac{\text{flops}}{\text{bytes\_moved}}, \qquad I_{\text{ridge}} = \frac{\text{peak\_flops}}{\text{peak\_bw}}, \qquad P_{\text{attainable}} = \min\!\left(\text{peak\_flops},\; I \cdot \text{peak\_bw}\right).$$

Classify `"bound"` as `"memory"` when $I < I_{\text{ridge}}$, and `"compute"` when $I \ge I_{\text{ridge}}$. Return a dictionary with keys `"arithmetic_intensity"`, `"ridge_point"`, `"attainable_flops_per_s"`, and `"bound"`.

Compute all formulas yourself. Do not call `OccupancyModel.compute` or `RooflineModel.evaluate` from `learnai.kit.gpumodel`.

## Mental model

| resource or metric | common pitfall | hardware rule |
|---|---|---|
| partial warp (`threads_per_block = 40`) | charging `40 * regs_per_thread` registers | hardware allocates 2 full warps (`64 * regs_per_thread`) |
| tiny block (`threads_per_block = 32`) | assuming 64 blocks fit on a 64-warp SM | SM block table caps `active_blocks` at `max_blocks_per_sm` (32) |
| zero shared memory (`smem_bytes = 0`) | tagging `"shared_memory"` as limiter on a tie | unused resources never report as the limiter |
| ridge boundary ($I = I_{\text{ridge}}$) | returning `I * peak_bw` uncapped | cap at `peak_flops` and classify as `"compute"` |

> [!CHECK Why does a 32-thread block on an NVIDIA A100 reach at most 50% occupancy even with zero shared memory and minimal registers?]
> An A100 SM holds at most 32 resident blocks (`max_blocks_per_sm = 32`). With 1 warp per block, 32 blocks provide 32 active warps out of the SM's 64-warp capacity, capping occupancy at `32 / 64 = 0.5`.

## Example

```python
from learnai.kit.gpumodel import GPUSpec

grid_dims((1000, 33), (256, 16))
# (4, 3)

compute_occupancy(GPUSpec.A100, threads_per_block=256, regs_per_thread=64, smem_bytes=32768)
# {
#     "warps_per_block": 8,
#     "blocks_by_warps": 8,
#     "blocks_by_regs": 4,      # 65536 // (8 * 32 * 64)
#     "blocks_by_smem": 5,      # 167936 // 32768
#     "active_blocks": 4,       # min(32, 8, 4, 5)
#     "active_warps": 32,
#     "occupancy": 0.5,
#     "limiter": "registers",
# }

roofline_attainable(1e12, 1e11, 67e12, 3.35e12)
# {
#     "arithmetic_intensity": 10.0,
#     "ridge_point": 20.0,
#     "attainable_flops_per_s": 33.5e12,
#     "bound": "memory",
# }

roofline_attainable(5e12, 1e11, 67e12, 3.35e12)
# {
#     "arithmetic_intensity": 50.0,
#     "ridge_point": 20.0,
#     "attainable_flops_per_s": 67.0e12,
#     "bound": "compute",
# }
```

## Constraints

- Integer outputs and string labels are compared for exact equality. Floating-point fields are compared to `rtol = 1e-6` and `atol = 1e-9`.
- `GPUSpec.A100` (`164 KB` shared memory, `19.5 TFLOP/s` FP32, `2.0 TB/s`) and `GPUSpec.H100` (`228 KB` shared memory, `67.0 TFLOP/s` FP32, `3.35 TB/s`) are both tested, along with random valid configurations in property checks.
- Calling `learnai.kit.gpumodel.OccupancyModel.compute` or `learnai.kit.gpumodel.RooflineModel.evaluate` is forbidden and rejected by the judge.

## Why this matters

Every GPU kernel launch chooses block dimensions, register pressure, and shared-memory tile sizes. Choosing a block size of 32 threads wastes half the SM's warp slots because of the 32-block limit, while requesting 65 registers per thread instead of 64 can drop occupancy by a step cliff and expose global memory latency.

The roofline model tells kernel engineers which optimization can actually move wall-clock time. Spending a week tuning fused arithmetic inside a memory-bound LayerNorm or elementwise activation cannot beat `AI * peak_bw`, whereas fusing two adjacent memory-bound passes halves `bytes_moved` and doubles attainable throughput.
