Start with `_needed_nodes(roots, target_nodes)`. A node belongs to the pruned subgraph if and only if it is reachable from `roots` along `next_edges` AND can reach at least one node in `target_nodes` along `next_edges`. You can compute this in two iterative passes: first traverse forward from `roots` to find all `reachable` nodes while recording reverse adjacency lists `parents[child]`; then traverse backward along `parents` from every target that appeared in `reachable`.

---

Inside `Engine._run_ready_queue`, when `inputs` is provided, identify every requested input by its `(node, slot)` target: for a leaf tensor, its `_grad_accumulator` at slot `0`; for a non-leaf tensor, its `grad_fn` at its `output_nr`. Store a list of input indices per `(node, slot)` so duplicate inputs work automatically, compute the pruned `needed` node set with `_needed_nodes`, and pass `needed` to `compute_dependencies`.

---

During the ready-queue loop, whenever a node pops, check its populated slots against `target_map` and record matching gradients into `captured`. Two extra guards keep pruning exact: ignore any root or child edge whose node is not in `needed`, and after capturing, skip calling `apply` on the popped node if pruning is active and none of its `next_edges` points to a node in `needed`.

---

In `grad`, normalize `outputs` and `inputs` to tuples, validate that every output and input requires gradients, normalize and shape-check `grad_outputs` (defaulting `None` entries to all-ones only for 1-element outputs), default `retain_graph` to `create_graph` when omitted, invoke `Engine.backward` with the input tuple and leaf accumulation disabled, and assemble the result tuple (returning `None` or raising `RuntimeError` mentioning `allow_unused` for any index absent from `captured`).
