## The idea

A fused reduction kernel collapses one axis of size `reduce_size` across `outer_size * inner_size` independent slices while fusing elementwise work both before and after the reduction. Assigning one 64-thread workgroup (`_WGSL_REDUCE_WG = 64`) to each output slice maps cleanly onto GPU shared memory:

1. **Four-region partition (`_partition_reduction_kernel`).** Every fused reduction kernel splits around its single `sum` or `amax` node into `prologue` (full input shape), the reduction node itself, `scalar_epi` (reduced shape), and `full_epi` (full input shape broadcast against the reduced scalar).
2. **Strided accumulation for arbitrary lengths.** Each thread `lid` strides by `64u` across `0 .. reduce_size - 1`, evaluating `prologue` in registers and folding into `local_acc` (`0.0` for `sum`, `-3.4028234e38` for `amax`). This handles `reduce_size < 64`, non-multiples of 64, and large hidden dimensions (`reduce_size > 64`) with one template.
3. **Conflict-free sequential tree reduction with uniform barriers.** Threads store `sdata[lid] = local_acc`, synchronize with `workgroupBarrier()`, and fold `sdata[lid]` with `sdata[lid + stride]` as `stride` halves from `32u` to `1u`. Keeping `workgroupBarrier()` outside `if (lid < stride)` satisfies WGSL's static uniformity analysis so every thread reaches every barrier.
4. **Prologue recomputation for `full_epi`.** Because a thread processes multiple `j` positions in its strided loop, intermediate prologue values (such as `exp(x - max)` in Softmax) cannot all remain in registers across the reduction barrier. When `full_epi` is non-empty, a second strided loop recomputes the transitive closure of needed prologue nodes in registers using the reduced scalar `sdata[0u]`, avoiding any temporary global buffer allocation.

## Reference solution (Python)

```python
def _partition_reduction_kernel(
    kernel: FusedKernel,
) -> tuple[list[str], str, list[str], list[str]]:
    red_names = [n for n in kernel.nodes if kernel.node_map[n].op in REDUCE_OPS]
    if len(red_names) != 1:
        raise GraphError(f"reduction kernel {kernel.name!r} must have 1 reduce op, got {red_names}")
    red_name = red_names[0]
    red_idx = kernel.nodes.index(red_name)
    red_node = kernel.node_map[red_name]
    assert red_node.type is not None
    red_out_shape = red_node.type.shape
    prologue = list(kernel.nodes[:red_idx])
    scalar_epi: list[str] = []
    full_epi: list[str] = []
    for n in kernel.nodes[red_idx + 1 :]:
        nd = kernel.node_map[n]
        assert nd.type is not None
        if nd.type.shape == red_out_shape:
            scalar_epi.append(n)
        else:
            full_epi.append(n)
    return prologue, red_name, scalar_epi, full_epi
```

`emit_reduction_wgsl` emits the 16-byte-aligned `Params` struct (`outer_size`, `reduce_size`, `inner_size`, dynamic full/scalar input views, output offsets), the strided prologue loop, the 64-thread sequential tree reduction, the `lid == 0u` scalar epilogue stores, and the optional `full_epi` strided loop. `pack_reduction_params` packs the matching `u32` words via `_reduction_axis_info` and launches `(max(1, outer_size * inner_size), 1, 1)` workgroups.

## Common mistakes

- **Initializing `amax` to `0.0`** (`amax_init_zero`): breaks any row whose elements are all negative, and injects `0.0` from idle threads whenever `reduce_size < 64`.
- **Reading only index `lid` without a strided loop** (`no_strided_loop`): silently drops every element at index `>= 64`.
- **Omitting `workgroupBarrier()`** (`missing_workgroup_barrier`): introduces shared-memory data races between threads writing `sdata` and threads reading `sdata[lid + stride]`.
- **Merging `full_epi` into `scalar_epi`** (`scalar_and_full_epi_mixed`): writes only a single element per row instead of broadcasting the reduced scalar across the full row in RMSNorm or Softmax.
- **Launching only `outer_size` workgroups** (`wrong_workgroup_grid`): works for last-axis reductions (`inner_size == 1`), but skips `inner_size - 1` slices per outer index when reducing a non-last axis.
- **Not recomputing prologue nodes inside `full_epi`** (`missing_full_epi_recompute`): references loop-local prologue variables out of scope in Softmax's `exp(x - m) / sum` epilogue.

## Complexity

Let $M = \text{outer\_size} \cdot \text{inner\_size}$ be the number of slices and $R = \text{reduce\_size}$. The shader launches $M$ workgroups of $W = 64$ threads; each workgroup does $O(R / W + \log W)$ sequential steps and uses $64 \times 4 = 256$ bytes of workgroup shared memory. Fused RMSNorm performs 2 reads of `x` (or 1 read if cached in L1/L2) and 1 write in a single dispatch, eliminating intermediate variance and normalized buffers.

## In the wild

WGSL static uniformity analysis (W3C WebGPU / WGSL specification, enforced by `naga` in `wgpu` 0.33.0) rejects `workgroupBarrier()` inside any branch conditioned on a non-uniform value such as `lid` or `j < params.reduce_size`. TorchInductor generates two reduction templates in `torch/_inductor/codegen/triton.py`: persistent reductions (holding the whole row in registers when small enough to avoid a second read) and looped reductions (streaming across arbitrary row lengths, recomputing or reloading in a second pass when `full_epi` consumes the reduced scalar).

**The same.** Both `forge` and TorchInductor fuse prologue elementwise ops, a single-axis reduction, scalar epilogues, and broadcast row epilogues into one kernel with uniform barrier placement.

**Different.** TorchInductor picks between persistent register-resident reductions and multi-block split-K reductions based on row size and hardware occupancy, whereas `forge` uses a single portable 64-thread looped template that fits well inside WebGPU's 16 KB workgroup storage minimum.
