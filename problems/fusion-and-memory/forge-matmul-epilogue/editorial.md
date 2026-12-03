## The idea

Matrix multiplications account for the bulk of arithmetic in neural networks, while the bias adds, activations (`silu`, `relu`, `tanh`), and residual adds immediately following them are purely bandwidth-bound. Fusing those epilogue chains directly onto the `matmul` cluster lets a tiled GEMM kernel apply them in registers before writing the final tile to DRAM.

This lesson layers two final passes on top of `fuse_reductions`:

1. **Matmul epilogue and contiguous copy fusion (`fuse_matmul_epilogues`).** Starting from `fuse_reductions(graph)`, every elementwise cluster that directly consumes a `matmul` cluster at the exact `matmul` output shape is absorbed into the `matmul` cluster provided `check_partition_acyclic` passes. Because `_can_fuse_matmul_epilogue` requires `len(mm_nodes) == 1` and `op in ELEMENTWISE_OPS` for the candidate, `matmul -> matmul` chains and reductions never fuse into a `matmul`. A second pass merges independent same-shape `contiguous` copy kernels so multi-tensor layout materializations share one kernel launch.
2. **Memory-aware ready-list scheduling (`schedule_kernels`).** Once kernels are fused, the execution order of independent branches determines how many large intermediate buffers coexist in memory. Tracking `remaining_uses[buf]` for every non-weight buffer lets the scheduler compute the exact immediate memory delta `alloc_b - freed_b` of each ready kernel (excluding immutable weights and graph outputs that stay live until exit). Greedily picking the ready kernel with minimum `(alloc_b - freed_b, -freed_b, idx)` drains big intermediates before spawning new large branches.

## Reference solution (Python)

```python
def _can_fuse_matmul_epilogue(
    graph: Graph,
    mm_cluster: set[str],
    cand_cluster: set[str],
) -> bool:
    mm_nodes = [n for n in mm_cluster if graph.nodes[n].op == "matmul"]
    if len(mm_nodes) != 1:
        return False
    if any(graph.nodes[n].op not in ELEMENTWISE_OPS for n in cand_cluster):
        return False
    mm_type = graph.nodes[mm_nodes[0]].type
    assert mm_type is not None
    cand_shapes = {
        graph.nodes[n].type.shape for n in cand_cluster if graph.nodes[n].type is not None
    }
    if cand_shapes != {mm_type.shape}:
        return False
    return any(
        _resolve_operand_view(graph, inp)[0] in mm_cluster
        for n in cand_cluster
        for inp in graph.nodes[n].inputs
        if graph.nodes[inp].op != "const"
    )
```

`fuse_matmul_epilogues` starts from `fuse_reductions(graph)`, runs a fixed-point loop absorbing compatible elementwise epilogues onto `"matmul"` clusters with `check_partition_acyclic`, then runs a second fixed-point loop merging independent same-shape `"contiguous"` clusters. `schedule_kernels` computes producer-consumer dependencies and `remaining_uses`, then iteratively schedules the ready kernel minimizing `(alloc_b - freed_b, -freed_b, idx)`. `build_fused_plan(graph)` composes `schedule_kernels(fuse_matmul_epilogues(graph))`.

## Common mistakes

- **Skipping matmul epilogue fusion** (`no_epilogue_fusion`): leaves bias add, `silu`, and residual add in standalone kernels after `matmul`, doubling DRAM traffic.
- **Fusing `matmul -> matmul`** (`fuses_matmul_to_matmul`): collapses two dependent matrix multiplications into one cluster, violating the single-contraction tile kernel contract.
- **Omitting the output-shape equality check** (`fuses_mismatched_epilogue_shape`): fuses a broadcast-expanded elementwise consumer onto a smaller `matmul`, breaking 1-to-1 accumulator indexing.
- **Skipping `check_partition_acyclic`** (`skips_cycle_check_in_matmul`): merges `e = add(m1, m2)` onto `m1` instead of `m2` in `m1 -> m2 -> e`, creating a cycle `{m1, e} -> m2 -> {m1, e}`.
- **Skipping same-shape `contiguous` copy fusion** (`no_contiguous_fusion`): leaves independent same-shape layout materializations as separate copy launches.
- **Leaving `schedule_kernels` as a no-op** (`noop_schedule_kernels`): keeps breadth-first or arbitrary topological orders where large intermediates from multiple branches overlap, inflating peak live bytes.

## Complexity

Let $K$ be the number of fused kernels, $V$ the graph node count, and $E$ the edge count. `fuse_matmul_epilogues` runs in $O(K^2 (V + E))$ worst-case time. `schedule_kernels` inspects each ready kernel at each of the $K$ steps, taking $O(K^2 + E)$ time and $O(K + E)$ space.

## In the wild

TorchInductor's `Scheduler` (`torch/_inductor/scheduler.py`, `Scheduler.can_fuse` and template epilogue fusion) attaches pointwise epilogues directly onto Triton GEMM templates while keeping external/second matmuls in separate `ExternKernelSchedulerNode` or template kernels, and enforces `_can_fuse_peak_memory_check` alongside `will_fusion_create_cycle`. OpenXLA's `GemmFusion` and `HloMemoryScheduler` similarly fuse pointwise epilogues onto tiled matrix multiplications and schedule HLO clusters to minimize peak live buffer bytes before `HeapSimulator` assigns static arena offsets.

**The same.** Both `forge` and TorchInductor/OpenXLA fuse exact-shape elementwise epilogues onto single `matmul` kernels, enforce cycle legality on every merge, and run a memory-aware scheduler over the fused kernel DAG before liveness and arena allocation.

**Different.** OpenXLA's `LatencyHidingScheduler` balances peak memory against asynchronous collective/DMA overlap, and TorchInductor also supports fusing compatible prologues (such as quantized weight dequantization) into GEMM templates. `forge` uses a greedy net-memory-delta ready-list heuristic that feeds directly into `compute_liveness` and `plan_arena` in the next two lessons.
