In `_can_fuse_into_reduction(graph, red_cluster, cand_cluster, role)`, verify two structural preconditions first: `red_cluster` must contain exactly one node whose `op` is in `REDUCE_OPS`, and every node in `cand_cluster` must have `op in ELEMENTWISE_OPS` and share one uniform shape `cand_shape`. Compare `cand_shape` against `red_in_shape = graph.nodes[red_node.inputs[0]].type.shape` or `red_out_shape = red_node.type.shape` depending on `role`.

---

Why does `"row_epilogue"` require an extra check beyond `cand_shape == red_in_shape`? Call `_reduction_axis_info(red_in_shape, red_node.attrs.get("dim", None))`. Only when `axis_info is not None and axis_info[2] == 1` (`inner_size == 1`, meaning a last-axis or full reduction) can a workgroup broadcast the reduced scalar back across the contiguous reduced row in the same pass.

---

In `fuse_reductions(graph)`, start from `base = fuse_elementwise(graph)` so contiguous elementwise chains are already grouped into single clusters. Write a small helper `_try_merge(ri, ci, role)` that checks `_can_fuse_into_reduction(g, clusters[ri], clusters[ci], role)` and `check_partition_acyclic(g, trial)` before merging `clusters[ri] | clusters[ci]` with `kind = "reduction"`.

---

Inside the `while changed:` loop of `fuse_reductions`, run three passes in order and restart on any merge. First, merge any `"elementwise"` cluster `pi` whose node is resolved (via `_resolve_operand_view`) as an input of a node in reduction cluster `ri` with `role="prologue"`. Second, merge any `"elementwise"` cluster `ci` with a non-`const` input resolving into `ri` with `role="scalar_epilogue"`. Third, merge any `"elementwise"` cluster `ci` with a non-`const` input resolving into `ri` with `role="row_epilogue"`. Return `_plan_from_clusters(g, clusters, kinds)`.
