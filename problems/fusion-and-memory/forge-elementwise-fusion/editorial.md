## The idea

Elementwise fusion turns chains and shared-input fans of memory-bound pointwise ops into a small number of `FusedKernel` launches while leaving reductions, `matmul`, and `contiguous` ops intact and keeping zero-copy views out of the kernel stream.

Four pieces work together cleanly:

1. **View-aware cluster sorting (`_toposort_clusters`).** Zero-copy view nodes sit outside compute clusters. Walking `graph.topo_sort()` once propagates each compute node's cluster id through any `VIEW_OPS` chain into `root_cid`. Building deduplicated inter-cluster edges via `root_cid` and running Kahn's algorithm produces a valid schedule or raises `GraphError` on cycles.
2. **Kernel boundary extraction (`_build_kernel_from_cluster`).** A fused cluster can have multiple live-out values: any internal node read by an outside non-view node (directly or through a view) or referenced by `graph.outputs` stays in `kernel.outputs`. External operands resolve via `_resolve_operand_view` to `(root, ViewDescriptor)` so `inputs` holds deduplicated root buffers, `weight_inputs` flags immutable parameters, and inline `const` nodes stay in `node_map` without becoming buffer arguments.
3. **Kernel-by-kernel reference execution (`eval_plan`).** Stepping through `plan.kernels` in order and lazily materializing `VIEW_OPS` via `_eval_single_node_via_graph` checks both numerical equivalence against `eval_graph` and schedule validity (raising `GraphError` if a kernel reads an uncomputed non-view operand).
4. **Two-phase greedy fusion (`fuse_elementwise`).** Starting from `_materialize_view_outputs(fold_views(graph))`, vertical fusion collapses same-shape producer-consumer elementwise edges first, and horizontal fusion then merges same-shape sibling elementwise clusters that share at least one external input root buffer. Every merge checks `check_partition_acyclic` on the full trial partition before committing.

## Reference solution (Python)

```python
def fuse_elementwise(graph: Graph) -> KernelPlan:
    g = _materialize_view_outputs(fold_views(graph))
    order = g.topo_sort()
    clusters: list[set[str]] = []
    kinds: list[str] = []
    shapes: list[tuple[int, ...]] = []

    for name in order:
        node = g.nodes[name]
        if node.op in ("input", "const") or node.op in VIEW_OPS:
            continue
        assert node.type is not None
        clusters.append({name})
        if node.op in ELEMENTWISE_OPS:
            kinds.append("elementwise")
        elif node.op in REDUCE_OPS:
            kinds.append("reduction")
        elif node.op == "matmul":
            kinds.append("matmul")
        else:
            kinds.append("contiguous")
        shapes.append(node.type.shape)

    # 1. Vertical fusion: same-shape elementwise producer -> consumer if acyclic
    # 2. Horizontal fusion: same-shape elementwise siblings sharing an external input root if acyclic
    return _plan_from_clusters(g, clusters, kinds)
```

`_toposort_clusters` propagates `root_cid` through `VIEW_OPS` and runs Kahn's BFS (raising `GraphError` if `len(result) != len(clusters)`). `_build_kernel_from_cluster` identifies all live-out cluster nodes, resolves external non-const inputs through `_resolve_operand_view`, and populates `FusedKernel`. `eval_plan` evaluates each kernel sequentially and lazily computes views on demand.

## Common mistakes

- **Skipping horizontal sibling fusion** (`no_horizontal_fusion`): leaves shared-input siblings such as `relu(x)` and `neg(x)` in two separate kernels instead of one multi-output kernel.
- **Merging mismatched broadcast shapes** (`fuses_mismatched_shapes`): combines a `(1, 4)` producer with a `(3, 4)` consumer into one elementwise kernel whose iteration spaces do not match.
- **Skipping `check_partition_acyclic` before merging** (`skips_cycle_check`): merges `p` and `c` across an unfused `matmul` barrier in a diamond `p -> m -> c`, producing a cyclic cluster partition.
- **Outputting only `cluster_nodes[-1]`** (`only_last_node_output`): drops multi-output siblings and intermediate nodes consumed by downstream kernels like `matmul`.
- **Ignoring `VIEW_OPS` in `_toposort_clusters`** (`toposort_ignores_views`): misses dependencies routed through `permute`/`slice`/`expand`/`reshape`, allowing a consumer kernel to run before its producer.
- **Fusing unrelated siblings with no shared input** (`fuses_unrelated_siblings`): merges independent elementwise kernels on disjoint inputs, increasing register pressure with zero memory-bandwidth savings.

## Complexity

Let $V$ be the number of nodes, $E$ the number of edges, and $K \le V$ the initial compute cluster count. Each successful merge shrinks $K$ by 1, so at most $K - 1$ merges occur. Checking `check_partition_acyclic` takes $O(V + E)$ per candidate pair, giving $O(K^2 (V + E))$ worst-case time on small-to-medium IR subgraphs. `_toposort_clusters` and `_build_kernel_from_cluster` each run in $O(V + E)$.

## In the wild

OpenXLA splits vertical and horizontal fusion into `InstructionFusion` (`xla/service/instruction_fusion.cc`) and `MultiOutputFusion`, merging elementwise chains first and then grouping compatible siblings that share operands to eliminate duplicate HBM reads. TorchInductor's `Scheduler` (`torch/_inductor/scheduler.py`, `Scheduler.can_fuse` and `Scheduler.fuse_nodes`) similarly groups pointwise `SchedulerNode`s with compatible iteration domains and shared buffers while verifying `will_fusion_create_cycle`.

**The same.** Both `forge` and OpenXLA/TorchInductor fold zero-copy views into kernel input indexing instead of launching view kernels, enforce cycle-free quotient partitions on every merge, and preserve every intermediate value consumed outside a fused cluster as an extra kernel output.

**Different.** OpenXLA and TorchInductor can duplicate cheap elementwise producers (for example cloning a `relu` or broadcast) to break diamond barriers or cross broadcast shape boundaries, and apply register-pressure and output-count caps on multi-output fusion. `forge` keeps producer nodes single-copy and requires exact output-shape equality so every fused elementwise kernel maps 1-to-1 onto a flat grid in `compiler-codegen`.
