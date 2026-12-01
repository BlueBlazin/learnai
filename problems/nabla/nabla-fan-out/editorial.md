## The idea

When a tensor feeds more than one downstream operation, its backward node has multiple incoming edges. By the multivariable chain rule, if $u$ affects the output along paths $1, \ldots, k$, then

$$
\frac{\partial L}{\partial u} = \sum_{j=1}^{k} \left(\frac{\partial L}{\partial u}\right)_{\text{path } j} .
$$

To compute that sum without re-traversing shared subgraphs, two invariants must hold:

1. **Order invariant.** Every consumer node $u$ executes before any node $v$ referenced by `u.next_edges`. A reversed post-order DFS produces such an ordering in $O(V + E)$ time, and writing the DFS iteratively avoids Python's recursion limit on deep graphs.
2. **Buffer-before-apply invariant.** Each node owns a list of `node.num_inputs` gradient slots. Incoming gradients from roots and from every finished consumer add into `buffers[target][edge.input_nr]`. Because `order` visits every consumer before `target`, all contributions to `target` have arrived and been summed by the time `target.apply(*slots)` runs once.

## Reference solution (Python)

```python
def topo_sort(roots):
    visited = set()
    post_order = []
    for root in roots:
        if root is None or root in visited:
            continue
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                post_order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for edge in node.next_edges:
                if edge.function is not None and edge.function not in visited:
                    stack.append((edge.function, False))
    post_order.reverse()
    return post_order
```

```python
class Engine:
    @staticmethod
    def backward(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ):
        return Engine._run_topo(roots, grad_outputs)

    @staticmethod
    def _run_topo(roots, grad_outputs):
        global _grad_enabled
        prev = _grad_enabled
        _grad_enabled = False
        try:
            root_edges = [_make_edge(r) for r in roots]
            root_nodes = [e.function for e in root_edges if e.function is not None]
            order = topo_sort(root_nodes)
            buffers = {node: [None] * node.num_inputs for node in order}
            for edge, g in zip(root_edges, grad_outputs):
                if edge.function is None or g is None:
                    continue
                slots = buffers[edge.function]
                slot = edge.input_nr
                slots[slot] = g if slots[slot] is None else slots[slot] + g
            for node in order:
                slots = buffers[node]
                if all(g is None for g in slots):
                    continue
                grads_out = node.apply(*slots)
                for i, (edge, g_in) in enumerate(zip(node.next_edges, grads_out)):
                    if edge.function is None or g_in is None:
                        continue
                    if i < len(node.input_metadata):
                        expected = node.input_metadata[i].shape
                        if g_in.shape != expected:
                            raise NotImplementedError  # nabla-broadcast-arith
                    dst_slots = buffers[edge.function]
                    slot = edge.input_nr
                    dst_slots[slot] = g_in if dst_slots[slot] is None else dst_slots[slot] + g_in
        finally:
            _grad_enabled = prev
```

The second `if node in visited: continue` check inside `topo_sort`'s stack loop is essential on diamonds: both branches can push a shared child onto `stack` before the first branch pops and marks it visited. Without that check, the shared node would appear twice in `post_order` and execute twice.

## Common mistakes

- **Overwriting instead of summing at fan-out** (`overwrites_fanout_buffer`): replacing `dst_slots[slot] = g_in` drops earlier incoming gradients on `x * x` and diamonds.
- **Falling back to `_run_chain`** (`skips_topo_uses_chain`): runs shared diamond nodes multiple times (exponentially many on chained diamonds) and ignores multi-root inputs.
- **Returning post-order without reversing** (`wrong_topo_order_unreversed`): visits leaves before consumers, so leaves receive `None` slots and never accumulate gradients.
- **Omitting deduplication in `topo_sort`** (`runs_node_twice_on_diamond`): emits a shared node twice, calling `apply` twice and double-counting ancestor gradients.
- **Overwriting root buffers on duplicate roots** (`drops_root_fanout_sum`): drops the first seed when `Engine.backward([y, y], [g1, g2])` passes two contributions to the same root.
- **Ignoring `edge.input_nr`** (`ignores_input_nr_slot`): always writing into slot `0` corrupts gradients on multi-output nodes (`num_inputs > 1`).
- **Using recursive DFS in `topo_sort`** (`recursive_topo_sort`): crashes with `RecursionError` on chains deeper than ~1,000 nodes.
- **Skipping the broadcast shape-mismatch hand-off** (`forgets_shape_handoff`): passes an un-reduced gradient of the wrong shape directly into a smaller leaf instead of raising `NotImplementedError` until `sum_to_size` is added.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

For a DAG with $V$ reachable nodes and $E$ edges, `topo_sort` visits each node and edge once: $O(V + E)$ time and $O(V)$ stack and visited-set memory. `Engine._run_topo` calls each node's `apply` at most once, so graph scheduling overhead is $O(V + E)$ regardless of how many paths exist through chained diamonds.

## In the wild

PyTorch's backward scheduler lives in `torch/csrc/autograd/engine.cpp` (`Engine::compute_dependencies`, `Engine::evaluate_function`) and `torch/csrc/autograd/engine.h` (`ReadyQueue`, `CompareNodeTaskTime`), with the edge-merging contract documented in `torch/csrc/autograd/node.h`.

- **The same.** Both engines guarantee that a `Node` runs only after every consumer has delivered its gradient, and both sum multiple edges targeting the same `(node, input_nr)` slot into a per-node input buffer before calling `node.apply`. As `node.h` puts it: "When two or more Edges (from different sources) point at the same input to a Node, the values produced along all of these edges are implicitly summed prior to being forwarded to the target Node."
- **Different.** Rather than precomputing a static `topo_sort` list, PyTorch uses Kahn's algorithm: `compute_dependencies` counts each node's incoming edges up front, and `Engine::evaluate_function` decrements each child's count as gradients arrive, pushing a node onto a per-device `ReadyQueue` (`std::priority_queue` ordered by highest `sequence_nr` first) when its count hits zero. That dynamic ready queue lets PyTorch execute independent branches concurrently across CPU and GPU threads and free intermediate activations sooner by running recently created nodes first. You will replace `_run_topo` with that exact dependency-count and `ReadyQueue` engine in `nabla-internals`.
