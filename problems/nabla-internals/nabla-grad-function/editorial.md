## The idea

`nabla.grad` turns reverse-mode differentiation into a pure functional operator over arbitrary subgraphs:

1. **Two-pass subgraph pruning (`_needed_nodes`).** Walking forward from `roots` along `next_edges` discovers the reachable graph and builds reverse parent edges. Walking backward along those parent edges from `target_nodes & reachable` marks the exact intersection of "reachable from `roots`" and "can reach `target_nodes`". Every node outside this set is excluded from `compute_dependencies` and never enters `ReadyQueue`.
2. **Slot-indexed capture in `Engine._run_ready_queue`.** A leaf input is identified by `(inp._grad_accumulator, 0)` and a non-leaf input by `(inp.grad_fn, inp.output_nr)`. Mapping each `(node, slot)` to a list of output positions captures gradients for leaves, intermediates, multi-output nodes (`split`/`unbind`), and duplicate inputs uniformly without mutating `.grad` (`accumulate_grad=False`).
3. **Stopping at target boundaries.** Once a popped node records any captured gradients, if none of its `next_edges` enters `needed`, the engine skips `node.apply(*slots)` completely. Nodes strictly upstream of a requested non-leaf input therefore never execute.

## Reference solution (Python)

```python
def _needed_nodes(roots, target_nodes):
    reachable = set()
    parents = {}
    stack = []
    for root in roots:
        if root is not None and root not in reachable:
            reachable.add(root)
            stack.append(root)
    while stack:
        node = stack.pop()
        for edge in node.next_edges:
            child = edge.function
            if child is None:
                continue
            parents.setdefault(child, []).append(node)
            if child not in reachable:
                reachable.add(child)
                stack.append(child)
    needed = set()
    back_stack = [t for t in target_nodes if t in reachable]
    for t in back_stack:
        needed.add(t)
    while back_stack:
        cur = back_stack.pop()
        for parent in parents.get(cur, ()):
            if parent not in needed:
                needed.add(parent)
                back_stack.append(parent)
    return needed
```

In `Engine._run_ready_queue`, when `inputs is not None`, the engine constructs `target_map[(node, slot)] -> [idx, ...]` and `needed = _needed_nodes(root_nodes, target_nodes)`, passes `needed=needed` to `compute_dependencies`, filters root seeding and child propagation by `node in needed`, captures matching `(node, slot_idx)` gradients into `captured[idx]` as each node pops, skips `node.apply(*slots)` when no outgoing edge remains in `needed`, and returns `captured`.

`grad(...)` normalizes `outputs` and `inputs` into tuples, validates `requires_grad` on all outputs and inputs, builds and shape-checks `seed_list` from `grad_outputs` (defaulting `None` seeds to `ones_like` only for 1-element outputs), defaults `retain_graph = bool(create_graph)` when `retain_graph is None`, invokes `Engine.backward(..., inputs=in_tuple, accumulate_grad=False)`, and maps `captured` into the returned tuple (raising `RuntimeError` for missing entries unless `allow_unused=True`).

## Common mistakes

- **Passing `accumulate_grad=True` in `grad`** (`mutates_leaf_grad`): corrupts leaf `.grad` attributes instead of keeping `grad` purely functional.
- **Only checking `_grad_accumulator` for `inputs`** (`fails_on_non_leaf_inputs`): ignores `inp.grad_fn` and `inp.output_nr`, breaking differentiation with respect to intermediate tensors.
- **Skipping `_needed_nodes` pruning** (`skips_needed_nodes_pruning`): runs `apply` on unrelated sibling branches and nodes upstream of non-leaf targets.
- **Returning `None` for unused inputs when `allow_unused=False`** (`ignores_allow_unused_false`): hides disconnected graph bugs instead of raising `RuntimeError`.
- **Raising for unused inputs when `allow_unused=True`** (`ignores_allow_unused_true`): breaks callers that intentionally allow optional unused inputs.
- **Ignoring `grad_outputs`** (`ignores_grad_outputs`): seeds every output with ones instead of the supplied vector-Jacobian weights.
- **Returning a bare `Tensor` for a single input** (`unwraps_single_input_tuple`): violates PyTorch's contract that `grad` always returns a tuple matching `inputs`.
- **Unconditionally retaining the graph** (`always_retains_graph`): leaks saved tensors instead of defaulting `retain_graph` to `bool(create_graph)`.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

`_needed_nodes` runs two iterative graph traversals in $O(V + E)$ time and $O(V + E)$ space (with zero recursion), where $V$ and $E$ are the nodes and edges reachable from `roots`. Backward execution then costs $O(V_{\text{needed}} \log V_{\text{needed}} + E_{\text{needed}})$, completely independent of the size of pruned branches.

## In the wild

PyTorch 2.15 implements `grad` and subgraph pruning across three files:

- **`torch/autograd/__init__.py`**: defines `grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, only_inputs=True, allow_unused=None, ...)`, normalizing tensors, validating `grad_outputs`, defaulting `retain_graph = create_graph`, and calling `Variable._execution_engine.run_backward(...)` with `accumulate_grad=False`.
- **`torch/csrc/autograd/engine.h`**: declares `Engine::execute(roots, inputs, keep_graph, create_graph, accumulate_grad, outputs)` and `Engine::compute_dependencies(Node* root, GraphTask& task, uint64_t min_topo_nr)`.
- **`torch/csrc/autograd/graph_task.h`**: defines `GraphTask::ExecInfo` (holding `bool needed_` and `std::unique_ptr<std::vector<Capture>> captures_`, with `should_execute()` returning `needed_ || captures_`), `exec_info_`, and `captured_vars_`.

**The same.** Both engines run the same dependency-count ready-queue loop with `accumulate_grad=False`, prune out every node that cannot reach a requested input, capture gradients by `(node, slot)` into a separate output list, and skip executing a capture-only node whose outgoing edges are not needed.

**Different.** PyTorch avoids traversing deep subgraphs below every requested input during `compute_dependencies` by tracking each node's `topological_nr` (longest path length to a leaf) and stopping early whenever `next.topological_nr() < min_topo_nr`, whereas `nabla` computes exact reachability with `_needed_nodes` in two clean iterative passes.
