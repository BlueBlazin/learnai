For `fold_constants(graph)`, clone `graph` and walk `out.topo_sort()`. Maintain a dictionary `const_vals` mapping known constant node names to their NumPy arrays. Whenever a non-`input` node has non-empty `inputs` and every input is in `const_vals`, evaluate it with `_eval_single_node_via_graph(node, const_vals)` and replace `out.nodes[name]` with a contiguous `const` node of the inferred dtype (`"bool"`, `"int64"`, or `"float32"`). Call `eliminate_dead_code(out)` at the end.

---

For `_simplify_once(graph, *, assume_finite=False)`, guard every identity rewrite (`x + 0`, `0 + x`, `x - 0`, `x * 1`, `1 * x`, `x / 1`, `x ** 1`) with a helper `_same_shape_dtype(src_name, node_name)` that checks `ta.shape == tb.shape and ta.dtype == tb.dtype` whenever both types are present. Never rewrite `0 - x`, `1 / x`, or `1 ** x`. Only enable `x * 0 -> 0` and `x - x -> 0` when `assume_finite=True` and `node.type is not None`.

---

For nested views in `_simplify_once`:
- `reshape(x)` collapses to `x` if both types exist and share `shape`; `reshape(reshape(x, s1), s2)` rewires `node.inputs = src.inputs`.
- `permute(x, dims)` collapses to `x` if `dims == tuple(range(len(dims)))`; `permute(permute(x, src_dims), dims)` rewires `node.inputs = src.inputs` and sets `node.attrs["dims"] = tuple(src_dims[d] for d in dims)`.
- `expand(x)` collapses to `x` on equal shapes, and `contiguous(contiguous(x))` collapses to `src.name`.
Call `eliminate_dead_code(out)` and return `(out, changed)`.

---

In `simplify_algebra(graph, *, assume_finite=False, max_iters=16)`, clone `graph`, call `infer_types(cur)` if all `cur.inputs` have `type is not None`, then loop up to `max_iters` times: snapshot `[(n.name, n.op, n.inputs) for n in cur.nodes.values()]`, run `fold_constants`, `_simplify_once(..., assume_finite=assume_finite)`, `eliminate_common_subexpressions`, and `infer_types` (when inputs are typed), and break once `not changed` and the snapshot matches.
