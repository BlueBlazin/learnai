## The idea

When a graph's minimum simultaneously live activation set exceeds the device memory budget $M$, no arena packing alone can make it fit. Rematerialization resolves the conflict by explicitly freeing live tensors that will be needed again later, freeing memory for the current step, and recomputing those evicted tensors on demand when their later consumers run.

Four pieces work together in `forge`:

1. **Operator FLOP model (`estimate_op_flops`).** Rematerialization quality depends on distinguishing cheap ops from expensive ops. Views and constants cost `0` FLOPs, simple elementwise ops cost $1\times$ output elements, transcendentals (`exp`, `silu`, `tanh`, etc.) cost $4\times$, reductions cost input elements, and `matmul` costs $2 \cdot \text{numel}(C) \cdot K$.
2. **Exact budget and dependency verifier (`verify_remat_schedule`).** Simulating every `RematStep` step-by-step guarantees that inputs are live when consumed, peak live activation bytes never cross `memory_budget_bytes` (with weights, constants, and views contributing `0` bytes), and all graph outputs are live at exit.
3. **Schedule interpreter (`eval_remat_schedule`).** Replays `"compute"` steps via `_eval_single_node_via_graph` and drops freed buffers from `env` on `"free"`, proving that rematerialized tensors match the original graph numerically.
4. **Demand-driven budgeted scheduler (`schedule_with_budget`).** Walks nodes in topological order using a recursive `_ensure_live(name, pinned, future_needed)` routine. Pinning already-ready operands of the current node prevents livelock where preparing operand 2 evicts operand 1. Before evicting any still-needed tensor, `_free_dead` reclaims every tensor absent from the ancestor closure of remaining targets and graph outputs. When eviction is unavoidable, selecting the candidate with minimum `(is_output, recompute_cost / nbytes, -nbytes, name)` evicts large, cheap elementwise tensors while protecting expensive `matmul` activations.

## Reference solution (Python)

```python
def estimate_op_flops(node: Node, graph: Graph) -> int:
    if node.op in ("input", "const") or node.op in VIEW_OPS:
        return 0
    assert node.type is not None
    if node.op == "matmul":
        ta = graph.nodes[node.inputs[0]].type
        assert ta is not None
        return 2 * node.type.numel * ta.shape[-1]
    if node.op in REDUCE_OPS:
        in_t = graph.nodes[node.inputs[0]].type
        assert in_t is not None
        return in_t.numel
    if node.op in ("exp", "log", "sqrt", "rsqrt", "silu", "tanh", "pow"):
        return 4 * node.type.numel
    return node.type.numel
```

`verify_remat_schedule` clones and type-checks the graph, tracks `live` and `live_bytes` across every `RematStep`, and raises `GraphError` on missing inputs, invalid frees, unknown names/actions, or missing final outputs, and `MemoryBudgetError` whenever `live_bytes > memory_budget_bytes`. `eval_remat_schedule` executes the same step list against NumPy arrays using `_eval_single_node_via_graph`. `schedule_with_budget` drives `_ensure_live` across topological targets, frees dead buffers first, evicts the lowest recompute-cost-per-byte unpinned non-permanent tensor whenever `live_bytes + need > memory_budget_bytes`, ensures all graph outputs are live at the end, and self-checks with `verify_remat_schedule`.

## Common mistakes

- **Skipping eviction of future-needed tensors** (`no_remat_eviction`): only frees dead tensors and raises `MemoryBudgetError` whenever skip connections force live bytes over budget, failing graphs that fit easily with rematerialization.
- **Evicting high-FLOP tensors before cheap ones** (`evicts_expensive_first`): chooses the wrong comparison direction on `recompute_cost / nbytes`, recomputing heavy `matmul` ops instead of cheap `relu` activations and blowing past the FLOP budget.
- **Omitting the peak-budget check in `verify_remat_schedule`** (`verify_ignores_budget`): fails to raise `MemoryBudgetError` when initial inputs or a compute step exceeds `memory_budget_bytes`.
- **Omitting operand liveness checks in `verify_remat_schedule`** (`verify_skips_missing_input_check`): allows schedules that read already-freed or uncomputed operands.
- **Omitting the final output liveness check in `verify_remat_schedule`** (`verify_skips_output_live_check`): accepts schedules that free a required graph output before termination.
- **Charging `matmul` by output size only** (`wrong_matmul_flops`): forgets the $2 K$ contraction factor in `estimate_op_flops`, making `matmul` look as cheap to recompute as a `relu`.

## Complexity

Let $V$ be the number of graph nodes, $E$ the number of edges, and $S$ the length of the emitted schedule. `estimate_op_flops` is $O(1)$. `verify_remat_schedule` runs in $O(V + E + S)$ time and $O(V)$ space. Each eviction in `schedule_with_budget` scores up to $V$ live candidates by traversing missing ancestors in $O(V + E)$, so the greedy heuristic runs in polynomial time in $V$ and $S$ (guarded against thrashing by a recursion depth limit of `4 * len(order)`).

## In the wild

Sublinear-memory training began with Chen et al. (2016, "Training Deep Nets with Sublinear Memory Cost", arXiv:1604.06174), which partitions an $n$-layer sequential graph into $\sqrt{n}$ segments and checkpoints segment boundaries to reach $O(\sqrt{n})$ peak memory with roughly one extra forward pass (or $O(\log n)$ memory recursively at $O(n \log n)$ compute). Checkmate (Jain et al. 2020, MLSys 2020, arXiv:1910.02653) generalizes this to arbitrary DAGs with skip connections and non-uniform operator costs using a Mixed-Integer Linear Program over binary compute variables $R_{t,i}$ and retention variables $S_{t,i}$ that minimizes $\sum_{t,i} C_i R_{t,i}$ subject to dependency availability ($R_{t,j} \le S_{t,i} + R_{t,i}$) and peak memory $\le M$. Production compilers such as OpenXLA's `HloRematerialization` use greedy cost-per-byte eviction heuristics closely related to `forge`'s `schedule_with_budget` to scale to thousands of HLO ops in milliseconds.

**The same.** Both `forge` and production rematerializers model explicit compute/free schedules, enforce operand availability and peak activation budgets, exclude immutable weights/views from activation bytes, and rank eviction victims by recompute compute cost per byte freed.

**Different.** Checkmate solves a global MILP (or LP rounding) over all stages jointly to find near-optimal multi-step checkpoints, and PyTorch's `torch.utils.checkpoint` / AOTAutograd min-cut partitioner (from `forge-mincut-partition`) operate at the forward-backward boundary rather than step-by-step greedy eviction.
