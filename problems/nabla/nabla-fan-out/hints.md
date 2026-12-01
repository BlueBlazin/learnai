For iterative post-order DFS in `topo_sort`, push `(node, False)` to explore a node and `(node, True)` to emit it after its children finish. When popping `(node, False)`, check `if node in visited: continue` first (because two paths in a diamond can push the same node before either pops it), mark it visited, push `(node, True)`, and then push each unvisited non-`None` `edge.function` as `(child, False)`. Reversing the collected post-order puts every consumer before its inputs.

---

Think carefully about why `buffers[node]` is a list of length `node.num_inputs` indexed by `edge.input_nr`, rather than a single tensor per node. Single-output ops always have `num_inputs == 1` and `input_nr == 0`, while multi-output ops (such as `split` and `unbind` later) create one node with multiple input gradient slots.

---

Both root seeding and edge forwarding must **sum** into a slot when it is already non-`None` (`slots[slot] = g if slots[slot] is None else slots[slot] + g`). Overwriting drops one branch of `x * x`, a diamond, or a repeated root.

---

Check two edge cases in `Engine._run_topo`: keep the `_grad_enabled = False` guard inside `try / finally` (just like `_run_chain`), and check `if i < len(node.input_metadata) and g_in.shape != node.input_metadata[i].shape: raise NotImplementedError` before forwarding `g_in` to `buffers[edge.function]`.
