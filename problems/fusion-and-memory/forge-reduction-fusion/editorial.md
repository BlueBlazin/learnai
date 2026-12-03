## The idea

Reduction ops (`sum`, `amax`) read an entire reduction slice per output element. Running elementwise transforms before or after a reduction as standalone kernels wastes extra full-tensor DRAM passes. Reduction fusion absorbs three elementwise regions around each reduction node while preserving a clean single-reduction contract for GPU codegen:

1. **Prologue (`role="prologue"`):** elementwise clusters feeding the reduction with shape equal to `red_in_shape` (such as `x * x` in RMSNorm or `exp(x - m)` in Softmax). The reduction loop computes these values on the fly as it loads each element.
2. **Scalar epilogue (`role="scalar_epilogue"`):** elementwise clusters consuming the reduction with shape equal to `red_out_shape` (such as `rsqrt(sum / C + eps)`). One thread or warp applies these scalar ops to the reduced result right after the tree reduction.
3. **Row epilogue (`role="row_epilogue"`):** broadcast elementwise clusters consuming the reduction with shape equal to `red_in_shape` (such as `x * inv_rms * w` or `exp_x / sum`), allowed only when `_reduction_axis_info` reports `inner_size == 1` (last-axis or full reduction) so the same workgroup can iterate over the row using the reduced scalar in shared memory.

Running `fuse_elementwise(graph)` first collapses multi-op prologues (`sub -> exp`) and epilogues (`div -> add -> rsqrt`) into single clusters, so each reduction merge pulls in the entire chain at once while checking `check_partition_acyclic` to avoid cycles across unfusible barriers like `matmul`.

## Reference solution (Python)

```python
def _can_fuse_into_reduction(
    graph: Graph,
    red_cluster: set[str],
    cand_cluster: set[str],
    role: str,
) -> bool:
    red_nodes = [n for n in red_cluster if graph.nodes[n].op in REDUCE_OPS]
    if len(red_nodes) != 1:
        return False
    if any(graph.nodes[n].op not in ELEMENTWISE_OPS for n in cand_cluster):
        return False
    red_node = graph.nodes[red_nodes[0]]
    in_node = graph.nodes[red_node.inputs[0]]
    assert in_node.type is not None and red_node.type is not None
    red_in_shape = in_node.type.shape
    red_out_shape = red_node.type.shape
    cand_shapes = {
        graph.nodes[n].type.shape for n in cand_cluster if graph.nodes[n].type is not None
    }
    if len(cand_shapes) != 1:
        return False
    cand_shape = next(iter(cand_shapes))
    if role == "prologue":
        return cand_shape == red_in_shape
    if role == "scalar_epilogue":
        return cand_shape == red_out_shape
    if role == "row_epilogue":
        axis_info = _reduction_axis_info(red_in_shape, red_node.attrs.get("dim", None))
        if axis_info is None or axis_info[2] != 1:
            return False
        return cand_shape == red_in_shape
    return False
```

`fuse_reductions` starts from `fuse_elementwise(graph)` and loops to a fixed point over prologue, scalar-epilogue, and row-epilogue passes, merging any compatible `"elementwise"` cluster into a `"reduction"` cluster whenever `_can_fuse_into_reduction` and `check_partition_acyclic` both hold, then returns `_plan_from_clusters(g, clusters, kinds)`.

## Common mistakes

- **Skipping prologue fusion** (`skips_prologue_fusion`): leaves pre-reduction elementwise ops (`x.pow(2)`, `exp(x - m)`) in a separate kernel, adding an extra DRAM pass to RMSNorm and Softmax.
- **Skipping scalar epilogue fusion** (`skips_scalar_epilogue_fusion`): leaves post-reduction scalar ops (`sum / C + eps -> rsqrt`) unfused, preventing downstream row epilogues from connecting directly to the reduction kernel.
- **Skipping row epilogue fusion** (`skips_row_epilogue_fusion`): leaves `x * inv_rms * w` and `exp / sum` in standalone kernels, preventing RMSNorm from collapsing to 1 kernel and Softmax from collapsing to 2 kernels.
- **Allowing `row_epilogue` when `inner_size != 1`** (`allows_non_last_axis_row_epilogue`): fuses a full-tensor broadcast epilogue onto an outer-axis reduction (`dim=0`), breaking the contiguous row-workgroup assumption.
- **Merging two reductions into one kernel** (`merges_two_reductions`): fuses `amax` and `sum` in Softmax (or two reductions on different axes) into one kernel without a single-pass online algorithm, violating the single-reduction contract.
- **Skipping `check_partition_acyclic`** (`skips_cycle_check_in_reduction`): fuses both a prologue `p` and an epilogue `e` around a barrier `p -> matmul -> e`, creating a cyclic cluster partition.

## Complexity

Starting from $K$ elementwise-fused clusters on a graph with $V$ nodes and $E$ edges, at most $K - 1$ merges succeed. Each check runs `_can_fuse_into_reduction` in $O(|C|)$ and `check_partition_acyclic` in $O(V + E)$, giving $O(K^2 (V + E))$ worst-case time.

## In the wild

TorchInductor's `Scheduler` (`torch/_inductor/scheduler.py`, `Scheduler.can_fuse` and `can_fuse_reduction_pair`) fuses pointwise prologues and epilogues around reductions and checks strict reduction ordering plus `will_fusion_create_cycle`. OpenXLA's `InstructionFusion` (`xla/service/instruction_fusion.cc`) distinguishes input-fusion (prologue into a reduction) from loop-fusion and enforces reachability checks before merging.

**The same.** Both `forge` and TorchInductor/OpenXLA fuse elementwise prologues and epilogues around reductions to avoid materializing intermediate tensors in RMSNorm, LayerNorm, and Softmax, while verifying quotient acyclicity on every merge.

**Different.** TorchInductor also supports persistent reductions (holding an entire small row in registers across two dependent reductions such as Softmax `max` + `sum`, or `MixOrderReduction.can_fuse` for large shared-read sibling reductions when total elements exceed $5 \cdot 2^{20}$). `forge` enforces one reduction op per kernel so every fused reduction lowers cleanly to a single shared-memory tree-reduction shader in `forge-wgsl-reduction`.
