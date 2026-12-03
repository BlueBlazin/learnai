For `replace_all_uses(graph, old, new)`, first check that both `old` and `new` exist in `graph` (else raise `GraphError`). Then rewrite both `node.inputs` across every node in `graph.nodes.values()` and `graph.outputs` in place without removing `old` from `graph.nodes`.

---

For `eliminate_dead_code(graph)`, validate `graph` first, then run a backward DFS/BFS stack starting from `list(graph.outputs)` to collect the set `live` of all reachable node names. Build a new `Graph` iterating `graph.nodes.items()` in insertion order, keeping a node when `name in live` OR `(node.op == "input" and not node.attrs.get("is_weight", False))`. Copy any NumPy array in `node.attrs` so the returned graph does not alias the input graph.

---

For `_cse_key(node)`, return `None` for `"input"` nodes and `("const", _const_key(node))` for `"const"` nodes. For all other ops, sort `node.inputs` only when `node.op in COMMUTATIVE_OPS`, and include the semantic attributes `("dim", "keepdim", "shape", "dims", "starts", "stops", "steps")` (converting lists to tuples so `shape=[2, 12]` and `shape=(2, 12)` hash identically).

---

In `eliminate_common_subexpressions(graph)`, clone `graph` first and walk `out.topo_sort()`. At each node, remap `node.inputs` through `remap` BEFORE calling `_cse_key(node)`. That single ordering detail makes cascading CSE work in one pass. If `key` is already in `seen`, set `remap[name] = seen[key]`; otherwise set `seen[key] = name`. Finally remap `out.outputs` and return `eliminate_dead_code(out)`.
