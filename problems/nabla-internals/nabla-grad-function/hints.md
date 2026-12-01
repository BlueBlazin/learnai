Start with `_needed_nodes(roots, target_nodes)`. A node belongs to the pruned subgraph if and only if it is reachable from `roots` along `next_edges` AND can reach at least one node in `target_nodes` along `next_edges`. You can compute this in two iterative passes: first traverse forward from `roots` to find all `reachable` nodes while recording reverse adjacency lists `parents[child]`; then traverse backward along `parents` from every target that appeared in `reachable`.

---

Inside `Engine._run_ready_queue`, when `inputs is not None`, identify every requested input by its `(node, slot)` target: for a leaf tensor, `(inp._grad_accumulator, 0)`; for a non-leaf tensor, `(inp.grad_fn, inp.output_nr)`. Store a list of input indices per `(node, slot)` so duplicate inputs work automatically, compute `needed = _needed_nodes(root_nodes, target_nodes)`, and pass `needed=needed` to `compute_dependencies`.

---

During the ready-queue loop, whenever a node pops, check its populated slots against `target_map` and record matching gradients into `captured[idx]`. Two extra guards keep pruning exact: ignore any root or child edge whose node is not in `needed`, and after capturing, skip calling `node.apply(*slots)` if `needed is not None` and none of `node.next_edges` points to a node in `needed`.

---

In `grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False)`, normalize `outputs` and `inputs` to tuples, validate `requires_grad` on all of them, normalize and shape-check `grad_outputs` (defaulting `None` entries to `ones_like` only for 1-element outputs), default `retain_graph = bool(create_graph)` when `None`, call `Engine.backward(..., inputs=in_tuple, accumulate_grad=False)`, and assemble the result tuple (returning `None` or raising `RuntimeError` mentioning `allow_unused` for any index absent from `captured`).
