For `edmonds_karp(capacities, source, sink)`, copy `capacities` into a residual adjacency dict where every edge `(u, v)` also ensures reverse entry `residual[v].setdefault(u, 0.0)`. Loop with BFS from `source` to `sink` over edges with `cap > 0.0`. Compute `bottleneck` along the BFS parent chain; if `math.isinf(bottleneck)`, set `total_flow = math.inf` and break; otherwise subtract `bottleneck` from forward edges and add `bottleneck` to reverse edges. After termination, run one final BFS from `source` over edges with `cap > 0.0` to return `(total_flow, reachable)`.

---

For `_find_tangent_closure(graph, tangent_inputs)`, initialize `closure = set(tangent_inputs)` and walk `graph.topo_sort()`: add `name` whenever any of its `inputs` is already in `closure`. For `_node_save_cost(node)`, return `0.0` for `const` and `is_weight=True` inputs, `math.inf` for `node.op in VIEW_OPS` or `node.type is None`, and `float(node.type.nbytes)` otherwise.

---

For `_build_partition_flow_graph(graph, fwd_inputs, tangent_closure, banned_ops)`, give every node `X` two vertices `f"{X}__in"` and `f"{X}__out"`, plus `"__source__"` and `"__sink__"`:
- If `X in tangent_closure`: add `X__in -> __sink__` with capacity `math.inf`.
- Else: add `X__in -> X__out` with `_node_save_cost(node)`, and if `X in fwd_inputs` or `node.op in ("input", "const")` or `node.op in banned_ops` or `X in fwd_outputs`, add `__source__ -> X__in` with `math.inf`.
- For every node `X` and every `inp in node.inputs`: add `inp__out -> X__in` with `math.inf`.

---

In `mincut_partition`, infer types on a clone, run `edmonds_karp` on the flow graph, and find cut candidates where `name not in tangent_closure`, `f"{name}__in" in source_side`, and `f"{name}__out" not in source_side`. Walk backward from `bwd_outs`, stopping at cut candidates (not in `tangent_inputs`), to collect `bwd_saved_used` and `bwd_needed`. Build `fwd_graph` with all non-tangent nodes and outputs `[*fwd_outs, *saved_names]`, build `bwd_graph` with inputs `saved_names` + `tangent_inputs` and recomputed `bwd_needed` nodes with outputs `bwd_outs`, and prune both with `eliminate_dead_code`.
