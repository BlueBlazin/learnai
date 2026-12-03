## The idea

Splitting a joint forward-backward graph balances two competing goals: minimizing saved activation memory across the forward-backward boundary while never recomputing expensive operations (like `matmul`) or materializing zero-copy views (`reshape`, `permute`, `slice`, `expand`).

The AOTAutograd split-node reduction turns this into a standard **minimum s-t cut**:

1. **Vertex splitting.** Each node $X$ becomes two vertices $X_{\text{in}} \to X_{\text{out}}$ connected by an edge whose capacity equals the cost of saving $X$: `0.0` for immutable weights (`is_weight=True`) and `const` nodes (already resident), $\infty$ for `VIEW_OPS` (always recompute views instead of materializing them), and `float(X.type.nbytes)` for activation tensors.
2. **Pinning forward and backward sides.** Nodes that cannot be recomputed (forward inputs, constants, forward outputs, and `banned_ops`) get $\infty$-capacity edges from `__source__` to $X_{\text{in}}$. Nodes in `tangent_closure` (everything reachable forward from `tangent_inputs`) get $\infty$-capacity edges from $X_{\text{in}}$ to `__sink__`. Every data dependency `inp -> X` gets an $\infty$-capacity edge `inp__out -> X__in`.
3. **Exact optimal cut via Edmonds-Karp.** Because only `X__in -> X__out` edges of saveable non-view forward nodes have finite capacity, every finite s-t cut corresponds directly to a valid set of saved activations, and the min-cut minimizes total saved bytes globally. Any non-tangent node left on the sink side is cleanly recomputed inside `bwd_graph`.

## Reference solution (Python)

```python
def edmonds_karp(
    capacities: dict[str, dict[str, float]],
    source: str,
    sink: str,
) -> tuple[float, set[str]]:
    residual: dict[str, dict[str, float]] = {}
    for u, nbrs in capacities.items():
        residual.setdefault(u, {})
        for v, cap in nbrs.items():
            residual.setdefault(v, {})
            residual[u][v] = residual[u].get(v, 0.0) + float(cap)
            residual[v].setdefault(u, 0.0)
    residual.setdefault(source, {})
    residual.setdefault(sink, {})

    total_flow = 0.0
    while True:
        parent: dict[str, str | None] = {source: None}
        queue: deque[str] = deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            for v, cap in residual[u].items():
                if v not in parent and cap > 0.0:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            break
        bottleneck = math.inf
        cur = sink
        while cur != source:
            prev = parent[cur]
            assert prev is not None
            bottleneck = min(bottleneck, residual[prev][cur])
            cur = prev
        if math.isinf(bottleneck):
            total_flow = math.inf
            break
        cur = sink
        while cur != source:
            prev = parent[cur]
            assert prev is not None
            residual[prev][cur] -= bottleneck
            residual[cur][prev] += bottleneck
            cur = prev
        total_flow += bottleneck

    reachable: set[str] = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v, cap in residual[u].items():
            if v not in reachable and cap > 0.0:
                reachable.add(v)
                queue.append(v)
    return total_flow, reachable
```

`_find_tangent_closure` propagates forward reachability from `tangent_inputs` in topological order. `_build_partition_flow_graph` creates the split-node network with `_node_save_cost` capacities, `mincut_partition` extracts cut nodes (`X__in in source_side` and `X__out not in source_side`), walks backward from `bwd_outs` to collect only the saved nodes actually needed by backward plus all recomputed intermediates, and builds DCE-pruned `fwd_graph` and `bwd_graph`.

## Common mistakes

- **Saving every boundary node without min-cut** (`saves_all_boundary_nodes`): saves large expanded activations like `z` (64 B) instead of small upstream tensors like `x` (16 B).
- **Omitting `source -> X__in = inf` for `banned_ops`** (`allows_recomputing_banned_ops`): lets expensive `matmul` ops fall on the sink side and get recomputed in backward.
- **Assigning finite save cost to `VIEW_OPS`** (`saves_view_instead_of_recomputing`): allows min-cut to save a sliced or expanded view instead of recomputing it cheaply in backward.
- **Forgetting reverse residual edge updates in Edmonds-Karp** (`edmonds_karp_missing_reverse_edges`): gets stuck on greedy paths that must push flow backward to reach the true max-flow.
- **Only collecting 1-hop consumers of `tangent_inputs`** (`wrong_tangent_closure_direction`): checks `inp in tangent_inputs` instead of `inp in closure`, leaving multi-step backward nodes in `fwd_graph` with dangling inputs.
- **Charging full `nbytes` to immutable weights** (`charges_weights_full_bytes`): saves derived activation tensors instead of reusing already-resident weights at zero extra memory cost.

## Complexity

Let $V_f = 2V + 2$ and $E_f = O(V + E)$ be the vertices and edges of the split-node flow graph. Edmonds-Karp runs in $O(V_f \cdot E_f^2)$ worst-case time, and in practice finishes in milliseconds on compiler subgraphs. Graph extraction and DCE run in $O(V + E)$ time.

## In the wild

PyTorch 2.15 implements this exact partitioner in `torch/_functorch/partitioners.py` (`min_cut_rematerialization_partition` around line 4176, `get_node_weight` at lines 2662 to 2703, and flow-graph construction at lines 2745 to 2828).

**The same.** Both `forge` and PyTorch split every FX/SSA node `X` into `X_in -> X_out` with capacity equal to activation byte size, set weight `0` for static parameters (`treat_parameters_as_free_to_save=True`), set weight `math.inf` for view ops (`recompute_views=True`), pin compute-heavy ops (`mm`, `bmm`, `conv`, RNG, collectives) to `source` with `math.inf`, and pin `tangents_closure` to `sink` with `math.inf`.

**Different.** PyTorch solves the min-cut with a custom flat-array Dinic's algorithm in `torch/_functorch/_activation_checkpointing/min_cut.py` over the NetworkX flow graph constructed in `torch/_functorch/partitioners.py`, and scales activation weights by a proximity heuristic `mem_sz * (1.1 ** dist_from_bw)` (and `2 * mem_sz` for unfused intermediates) so ties prefer recomputing fusible ops close to the backward pass, whereas `forge` uses pure exact byte weights and an explicit Edmonds-Karp implementation.
