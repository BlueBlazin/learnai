In `_toposort_clusters(graph, clusters)`, a view node does not belong to any compute cluster, so an edge `cluster_0 -> permute -> cluster_1` will be missed unless you propagate cluster ownership across `VIEW_OPS`. Walk `graph.topo_sort()`: if `n` is in `node_to_cid`, set `root_cid[n] = node_to_cid[n]`; else if `graph.nodes[n].op in VIEW_OPS`, inherit `root_cid[n] = root_cid.get(node.inputs[0])`. Then run Kahn's algorithm over the deduplicated cluster edges and raise `GraphError` if fewer than `len(clusters)` clusters are emitted.

---

In `_build_kernel_from_cluster`, how do you find every live-out node of `cluster_nodes`? Scan all non-view nodes outside `node_set`: if any input `inp` or its `_resolve_operand_view(graph, inp)[0]` root belongs to `node_set`, that node is consumed outside the cluster. Also include any node in `cluster_nodes` that is in `graph.outputs` or is the resolved root of a node in `graph.outputs`. Keep `outputs` in `cluster_nodes` order.

---

In `eval_plan(plan, inputs)`, seed `env` with `plan.graph.inputs` (raising `GraphError` if any is missing) and all `"const"` nodes. Write a small recursive helper `_ensure_views(name)` that returns immediately if `name in env`, raises `GraphError` if `graph.nodes[name].op not in VIEW_OPS`, otherwise ensures `nd.inputs[0]` and evaluates `nd` via `_eval_single_node_via_graph`. Call `_ensure_views` on every operand before evaluating each node in each kernel, and on every name in `plan.outputs`.

---

In `fuse_elementwise(graph)`, run `g = _materialize_view_outputs(fold_views(graph))` and initialize one singleton cluster per compute node (skipping `"input"`, `"const"`, and `VIEW_OPS`). Run two fixed-point loops: first merge producer and consumer `"elementwise"` clusters with equal shapes whenever `check_partition_acyclic(g, trial)` is `True`; second merge pairs of `"elementwise"` clusters with equal shapes that share at least one non-`const` external input root buffer whenever `check_partition_acyclic(g, trial)` is `True`. Finish with `_plan_from_clusters(g, clusters, kinds)`.
