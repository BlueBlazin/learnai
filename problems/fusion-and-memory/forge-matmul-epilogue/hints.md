In `_can_fuse_matmul_epilogue(graph, mm_cluster, cand_cluster)`, check four conditions in order. First, `mm_cluster` must have exactly one `"matmul"` node. Second, every node in `cand_cluster` must have `op in ELEMENTWISE_OPS`. Third, the set of shapes in `cand_cluster` must equal `{mm_type.shape}`. Fourth, at least one non-`const` operand of `cand_cluster` must resolve through `_resolve_operand_view` to a node inside `mm_cluster`.

---

In `fuse_matmul_epilogues(graph)`, start from `base = fuse_reductions(graph)` and extract `g`, `clusters`, and `kinds`. First loop to a fixed point merging `"elementwise"` clusters onto `"matmul"` clusters whenever `_can_fuse_matmul_epilogue` and `check_partition_acyclic` hold (keeping `kind = "matmul"`). Then run a second fixed-point loop merging pairs of `"contiguous"` clusters with equal output shape whenever `check_partition_acyclic` holds, and return `_plan_from_clusters(g, clusters, kinds)`.

---

In `schedule_kernels(plan)`, map every buffer in `k.outputs` to its producer kernel index `producer_of[out] = idx`. For each kernel `idx` and each non-weight input `inp` in `k.inputs`, increment `remaining_uses[inp]` and record the dependency `producer_of[inp] -> idx` (deduplicating parallel edges). Track `out_roots = {_resolve_operand_view(graph, o)[0] for o in plan.outputs}` so graph outputs are never treated as freed.

---

Inside the `while ready:` loop of `schedule_kernels`, score each ready kernel `idx` with `key = (alloc_b - freed_b, -freed_b, idx)`, where `alloc_b` sums `nbytes` of `k.outputs` and `freed_b` sums `nbytes` of inputs `inp` not in `k.weight_inputs`, not in `out_roots`, and with `remaining_uses[inp] == 1`. Pop the minimum-key kernel, decrement `remaining_uses` for its inputs, and add consumers whose `indeg` drops to `0`.
