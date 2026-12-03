Start with the four graph-building methods (`add_input`, `add_const`, `add_node`, `set_outputs`) and `users`. Look closely at `add_const` when `dtype` is omitted: in Python, `isinstance(True, int)` is `True`, so check `bool` before `int`. Also remember that `add_node` may receive inputs whose nodes have not been inserted yet, and `users` should return each consumer at most once even if a node uses the same producer twice.

---

For `topo_sort`, use Kahn's algorithm: build an `indegree` map and a `consumers` adjacency list over `self.nodes`. While iterating through each node's `inputs`, first check that every input exists in `self.nodes` (else raise `GraphError`), and track a per-node `seen` set so repeated inputs like `mul(x, x)` increment `indegree` only once. If the resulting order has fewer names than `self.nodes`, a cycle exists and you must raise `GraphError`.

---

In `validate`, verify every `(key, node)` pair in `self.nodes` has `node.name == key` and `node.op in ALL_OPS`, verify every name in `self.outputs` exists in `self.nodes`, and then call `self.topo_sort()` so missing inputs and cycles are caught in one place.

---

In `eval_graph`, evaluate nodes in `topo_sort()` order into a dict `env`. Write a small `_promote_pair(a, b)` helper using the rank order `bool (0) < int64 (1) < float32 (2)`. Keep `float32` outputs explicitly cast to `np.float32` for `rsqrt`, `silu`, `div`, `matmul`, and float `sum`, and resolve `-1` entries in `expand` against the right-aligned source shape before calling `np.broadcast_to`.
