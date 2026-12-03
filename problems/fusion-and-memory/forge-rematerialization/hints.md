Start with `estimate_op_flops` and `verify_remat_schedule`. In `estimate_op_flops`, handle `input`/`const`/`VIEW_OPS` (0), `matmul` (`2 * node.type.numel * ta.shape[-1]`), `REDUCE_OPS` (input `numel`), the 7 transcendental ops (`4 * node.type.numel`), and default elementwise ops (`node.type.numel`). In `verify_remat_schedule`, always clone and run `infer_types` first, initialize `live` with all inputs and constants (charging `nbytes` only for non-weight inputs), and simulate each `"compute"` and `"free"` step strictly.

---

For `eval_remat_schedule`, seed `env` with `np.asarray(inputs[inp])` for every graph input and `np.asarray(nd.attrs["value"])` for every `"const"` node. On `"compute"`, call `_eval_single_node_via_graph(nd, {inp: env[inp] for inp in nd.inputs})`. On `"free"`, pop `step.name` from `env`. On any other action, raise `GraphError`.

---

In `schedule_with_budget`, work on `typed = infer_types(graph.clone())` in topological order (`targets = [n for n in order if n not in permanent]`). Precompute `ancestors[n]` for every node so you can compute the exact set of nodes still needed by remaining targets and `typed.outputs`, allowing you to free dead tensors for free before considering any eviction.

---

Write a recursive helper `_ensure_live(name, pinned, future_needed)` for `schedule_with_budget`. To compute `name`, first call `_ensure_live` on each operand `inp` in `nd.inputs` and add `inp` to `local_pinned` so preparing a later operand cannot evict an earlier operand of the same node. Next free dead tensors outside `local_pinned | future_needed | {name}`. While `live_bytes + _nbytes(name) > memory_budget_bytes`, pick a non-permanent, non-pinned live tensor with `_nbytes(v) > 0` minimizing `(1 if v in out_set else 0, recompute_cost(v, live) / nbytes(v), -nbytes(v), v)`, emit `RematStep("free", victim)`, and repeat (raising `MemoryBudgetError` if no candidates remain). Finally emit `RematStep("compute", name)` and ensure all graph outputs are live at the end.
