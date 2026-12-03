For `compute_occupancy`, think about what happens when `threads_per_block` is not a multiple of `spec.warp_size` (for example, `40` threads). How many warps does the SM allocate, and how many thread slots of registers does that block actually reserve?

---

Compute `warps_per_block = math.ceil(threads_per_block / spec.warp_size)` first, and compute `regs_per_block` using `warps_per_block * spec.warp_size * regs_per_thread` rather than `threads_per_block * regs_per_thread`. Then take the minimum of `spec.max_blocks_per_sm`, `blocks_by_warps`, `blocks_by_regs`, and `blocks_by_smem`.

---

Use the exact limiter precedence order so sentinel values for unused resources do not misfire:

```python
if active_blocks == blocks_by_warps:
    limiter = "warps"
elif regs_per_thread > 0 and active_blocks == blocks_by_regs:
    limiter = "registers"
elif smem_bytes > 0 and active_blocks == blocks_by_smem:
    limiter = "shared_memory"
else:
    limiter = "blocks"
```

For `roofline_attainable`, cap `attainable_flops_per_s` with `min(float(peak_flops), ai * float(peak_bw))` and set `bound = "memory" if ai < ridge else "compute"`.
