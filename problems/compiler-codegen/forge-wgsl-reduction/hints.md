Start with `_partition_reduction_kernel(kernel)`. Find all nodes whose `op in REDUCE_OPS` (raising `GraphError` unless there is exactly one), slice `prologue = list(kernel.nodes[:red_idx])`, and partition `kernel.nodes[red_idx + 1:]` by comparing `node.type.shape == red_node.type.shape` (`scalar_epi` if equal, `full_epi` otherwise).

---

In `emit_reduction_wgsl` and `pack_reduction_params`, keep the `Params` layout identical: start with `["outer_size", "reduce_size", "inner_size"]`, then loop over `_ordered_external_operands(kernel)` and register dynamic view fields against `full_shape` (indexed by `"full_idx"`) if the operand is used by `prologue | {red_name} | full_epi`, and against `red_out_shape` (indexed by `"row"`) if used by `scalar_epi`, followed by `out{oi}_off` for each output.

---

Inside the shader's `main`, set `local_acc = 0.0` for `sum` and `-3.4028234e38` for `amax`. Loop `for (var j: u32 = lid; j < params.reduce_size; j = j + 64u)` computing `full_idx = outer_i * params.reduce_size * params.inner_size + j * params.inner_size + inner_i`, store `sdata[lid] = local_acc`, call `workgroupBarrier()`, then halve `stride` from `32u` down to `1u` with `if (lid < stride) { ... }` followed by `workgroupBarrier()` outside the `if`.

---

For `full_epi`, run a second strided loop over `j`. Before emitting `full_epi` nodes, compute the transitive closure of `prologue` nodes referenced by `full_epi` (for example `softmax_sub` and `softmax_exp` needed by `softmax`), re-read the needed full-shape external operands, recompute those prologue nodes in order, then emit `full_epi` and store any output node to `arena[params.out_off + full_idx]`.
