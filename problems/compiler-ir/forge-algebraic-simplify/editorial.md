## The idea

Constant folding and algebraic simplification form a classic fixed-point rewrite loop:

- **Constant folding (`fold_constants`)** walks the graph in topological order so any constant subgraph of arbitrary depth evaluates in a single pass. Replacing folded nodes in place and calling `eliminate_dead_code` removes the now-unused constant operands.
- **Algebraic rewriting (`_simplify_once`)** removes identity arithmetic (`x + 0`, `x * 1`, `x - 0`, `x / 1`, `x ** 1`, `neg(neg(x))`) and simplifies redundant or nested view ops (`reshape`, `permute`, `expand`, `contiguous`). Two soundness guards are essential:
  1. **Type preservation:** an identity rewrite may drop an operation only when the kept operand already has the same shape and dtype as the operation's result. Otherwise `int64 + float32(0.0)` would silently drop dtype promotion or scalar broadcasting.
  2. **IEEE 754 safety:** `inf * 0.0`, `nan * 0.0`, `inf - inf`, and `nan - nan` all produce `NaN`. Collapsing `x * 0` or `x - x` to a zero constant is gated behind `assume_finite=True`.
- **Fixed-point iteration (`simplify_algebra`)** interleaves constant folding, algebraic rewriting, CSE, and type inference until neither `_simplify_once` nor the graph structure changes. One pass is insufficient for cascades such as `c1 - c2 -> 0` feeding `x + 0 -> x`, or three chained permutes composing to `(0, 1, 2)` and then vanishing.

## Reference solution (Python)

```python
def fold_constants(graph: Graph) -> Graph:
    out = graph.clone()
    const_vals: dict[str, np.ndarray] = {}
    for name in out.topo_sort():
        node = out.nodes[name]
        if node.op == "const":
            const_vals[name] = np.asarray(node.attrs["value"])
        elif node.op != "input" and node.inputs and all(inp in const_vals for inp in node.inputs):
            val = _eval_single_node_via_graph(node, const_vals)
            dt = (
                "bool"
                if val.dtype == np.bool_
                else "int64"
                if np.issubdtype(val.dtype, np.integer)
                else "float32"
            )
            arr = np.ascontiguousarray(val.astype(DTYPE_TO_NP[dt], copy=False))
            out.nodes[name] = Node(
                name=name,
                op="const",
                inputs=(),
                attrs={"value": arr},
                type=TensorType.contiguous(arr.shape, dt),
            )
            const_vals[name] = arr
    return eliminate_dead_code(out)
```

`_simplify_once` clones the graph and walks `out.topo_sort()`, applying `replace_all_uses` for identity rewrites (gated by `_same_shape_dtype`), composing nested `reshape` and `permute` nodes (`tuple(src_dims[d] for d in dims)`), and folding `x * 0` / `x - x` to zero `const` nodes only when `assume_finite=True`. `simplify_algebra` runs `infer_types` when inputs are typed, then iterates `fold_constants` -> `_simplify_once` -> `eliminate_common_subexpressions` -> `infer_types` up to `max_iters` times until the graph stabilizes.

## Common mistakes

- **Folding `x * 0` or `x - x` unconditionally** (`unsafe_zero_fold`): violates IEEE 754 semantics when `x` contains `NaN` or `Inf`.
- **Running only one pass** (`single_pass_only`): leaves behind identity permutes created by composing two permutes, or expressions unlocked after constant folding and CSE.
- **Omitting the shape and dtype guard** (`drops_dtype_shape_guard`): replacing `int64 + float32(0.0)` with `int64` or `() + (1, 1)` with `()` changes output dtype or shape.
- **Reversing permute composition order** (`wrong_permute_composition`): computing `tuple(dims[d] for d in src_dims)` instead of `tuple(src_dims[d] for d in dims)` scrambles non-symmetric 3-D permutes.
- **Treating `sub`, `div`, or `pow` as commutative** (`folds_non_commutative_left`): rewriting `0 - x`, `1 / x`, or `1 ** x` to `x` produces wrong values.
- **Skipping DCE after constant folding** (`fold_constants_skips_dce`): leaves dead folded constant operands inside the graph.

## Complexity

Each iteration visits every node and edge in $O(V + E)$ time (plus the cost of evaluating folded constant tensors). Bounded by `max_iters`, `simplify_algebra` runs in $O(\text{max\_iters} \cdot (V + E))$ time, and typically converges in 2 to 3 iterations.

## In the wild

PyTorch 2.15 implements constant folding in `torch/_inductor/constant_folding.py` (`constant_fold`) and fixed-point algebraic pattern rewrites in `torch/_inductor/fx_passes/post_grad.py` (alongside `torch/_decomp/__init__.py` core ATen decompositions).

**The same.** Both `forge` and TorchInductor fold pure constant subgraphs ahead of time, compose adjacent view metadata, guard shape/dtype preservation on identity eliminations, and avoid IEEE-unsafe zero folds unless explicitly permitted.

**Different.** TorchInductor runs a compiled pattern-matching trie over thousands of FX patterns (including device-aware constant folding that avoids materializing huge tensors like `torch.zeros(10000, 10000)` at compile time), whereas `forge` operates on its 25-op SSA IR with explicit, small rewrite rules.
