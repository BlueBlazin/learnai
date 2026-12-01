Think of `compute_dependencies` as counting incoming edges in a directed graph: every time you inspect a node's `next_edges`, you increment `deps[child]` for each edge target, including duplicate edges like `x * x`. Make sure you only push a child onto your traversal stack the first time you see it, or you will expand its outgoing edges multiple times on a diamond and over-count downstream dependencies.

---

Python's `heapq` is a min-heap, while `ReadyQueue` must pop the node with the **largest** `sequence_nr` first. Negating `sequence_nr` turns `heapq` into a max-heap, and placing a monotonically increasing tie-breaker integer between `-node.sequence_nr` and `node` prevents Python from ever trying to compare two `Node` instances when two nodes share the same sequence number.

---

In `Engine._run_ready_queue`, keep two maps keyed by `Node`: `deps` (remaining incoming edge counts from `compute_dependencies`) and `buffers` (holding an `InputBuffer` per node that has received at least one gradient). Seed `buffers` from `(root_edges, grad_outputs)` and push every root with `deps[node] == 0` into `ReadyQueue`. Inside the loop, pop from `ReadyQueue`, handle `AccumulateGrad` (respecting `accumulate_grad`), otherwise call `node.apply(*slots)`, un-broadcast each non-`None` input gradient against `node.input_metadata[i].shape` via `sum_to_size`, add it to `buffers[child]` at `edge.input_nr`, decrement `deps[child]`, and push `child` once `deps[child] == 0`.

---

Watch two subtle edge cases in `Engine._run_ready_queue`: first, wrap the entire backward pass in a `try ... finally` block so `_grad_enabled` is always restored to its prior value even if a node raises an exception; second, decrement `deps[child]` for every non-`None` `edge.function` even when `grads_out[i]` is `None`, and push `child` (with an empty `InputBuffer` if needed) when `deps[child]` reaches `0` so zero-dependency completion still propagates cleanly.
