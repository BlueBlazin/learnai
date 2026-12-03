## The idea

Lowering models and applying rewrites routinely produce unreachable nodes and repeated computations. Two linear-time SSA passes clean up any graph while preserving exact semantics:

- **Backward-reachability DCE.** Starting from `graph.outputs`, follow `node.inputs` edges backward to collect every transitively live node. This removes entire dead subgraphs in a single pass instead of peeling one leaf per pass. Non-weight runtime input placeholders (`is_weight=False`) are kept even when unused so the compiled function keeps its expected argument signature, while unused weights (`is_weight=True`) and dead constants are dropped.
- **Single-pass cascading CSE.** Walking the graph in topological order ensures every producer is processed before its consumers. Remapping each node's `inputs` through the alias table `remap` *before* computing its hash key means that once `s2 = add(b, a)` merges into `s1 = add(a, b)`, any downstream `exp(s2)` immediately rewrites to `exp(s1)` and merges into `exp(s1)` in the same pass.

## Reference solution (Python)

```python
def _cse_key(node: Node) -> tuple[Any, ...] | None:
    if node.op == "input":
        return None
    if node.op == "const":
        return ("const", _const_key(node))
    inputs = tuple(sorted(node.inputs)) if node.op in COMMUTATIVE_OPS else tuple(node.inputs)
    semantic_keys = ("dim", "keepdim", "shape", "dims", "starts", "stops", "steps")
    attrs_items = tuple(
        (k, tuple(v) if isinstance(v, list) else v)
        for k in semantic_keys
        if k in node.attrs
        for v in (node.attrs[k],)
    )
    return (node.op, inputs, attrs_items)


def eliminate_common_subexpressions(graph: Graph) -> Graph:
    out = graph.clone()
    seen: dict[tuple[Any, ...], str] = {}
    remap: dict[str, str] = {}
    for name in out.topo_sort():
        node = out.nodes[name]
        node.inputs = tuple(remap.get(inp, inp) for inp in node.inputs)
        key = _cse_key(node)
        if key is None:
            continue
        if key in seen:
            remap[name] = seen[key]
        else:
            seen[key] = name
    out.outputs = [remap.get(o, o) for o in out.outputs]
    return eliminate_dead_code(out)
```

`replace_all_uses` validates both names exist and rewrites every `node.inputs` tuple plus `graph.outputs` in place. `eliminate_dead_code` validates `graph`, computes `live` with an iterative DFS stack from `graph.outputs`, copies kept nodes (and deep-copies NumPy arrays in `attrs`) into a fresh `Graph` preserving insertion order, and returns it.

## Common mistakes

- **Dropping unused runtime inputs in DCE** (`dce_drops_unused_input`): deleting a non-weight `input` breaks callers that pass the model's full input dictionary.
- **One-pass zero-user DCE** (`dce_only_one_pass`): deleting only nodes with `len(users(n)) == 0` removes only the tail of a dead chain (`d3`), leaving `d1` and `d2` behind.
- **Sorting inputs for non-commutative ops** (`cse_merges_non_commutative`): treating `sub`, `div`, or `matmul` as commutative merges `sub(a, b)` with `sub(b, a)` and silently produces wrong numbers.
- **Ignoring commutativity on `add`/`mul`/`eq`** (`cse_ignores_commutativity`): misses canonical duplicates like `add(a, b)` and `add(b, a)`.
- **Omitting attributes from `_cse_key`** (`cse_ignores_attrs`): falsely merges `sum(x, dim=0)` with `sum(x, dim=1)` or `permute(x, (0, 2, 1))` with `permute(x, (2, 1, 0))`.
- **Hashing before remapping inputs** (`cse_no_cascade`): merges `s2 -> s1` but leaves `exp(s2)` unmerged with `exp(s1)`.
- **Forgetting `graph.outputs` in `replace_all_uses`** (`replace_skips_outputs`): updates consumer nodes while leaving stale names in `graph.outputs`.

## Complexity

Let $V = |\text{nodes}|$ and $E = \sum_{n \in V} |\text{inputs}(n)|$. `replace_all_uses`, `eliminate_dead_code`, and `eliminate_common_subexpressions` each run in $O(V + E)$ time (plus the byte hashing cost of constant tensors in `_const_key`).

## In the wild

PyTorch 2.15 implements dead-code elimination in `torch/fx/graph.py` (`Graph.eliminate_dead_code`) and value-numbering CSE in `torch/_functorch/compile_utils.py` (`fx_graph_cse`), built on `Node.replace_all_uses_with` in `torch/fx/node.py`.

**The same.** Both `forge` and PyTorch walk backward from outputs to keep only live nodes while preserving `placeholder` runtime inputs, rewrite uses across both nodes and outputs, hash expressions in topological order for single-pass cascading CSE, and separate pure value ops from unmergeable inputs.

**Different.** PyTorch's `Graph.eliminate_dead_code` and `fx_graph_cse` must also guard against impure (side-effecting) operators such as in-place mutations (`add_`), RNG ops (`rand`), and distributed collectives, which cannot be deleted or merged even when their arguments match. Because `forge`'s 25-op IR is strictly pure SSA with no in-place mutations or RNG ops, every non-input node is safe to eliminate when dead and safe to merge when its key matches.
