After this lesson, `forge` can evaluate compile-time constant subgraphs (`fold_constants`) and simplify algebraic and view identities to a fixed point (`simplify_algebra`) while preserving IEEE 754 `NaN` and `Inf` semantics by default. This lesson builds the algebraic simplifier of the `compiler-ir` module.

## What is already in your file

Your file includes `Graph`, `Node`, `TensorType`, `DTYPE_TO_NP`, `eval_graph`, `infer_types`, `replace_all_uses`, `eliminate_dead_code`, and `eliminate_common_subexpressions`, plus two given helpers for this lesson:

- `_is_scalar_const(node, value) -> bool`: returns `True` when `node` is a non-boolean `const` with `size == 1` whose finite scalar value equals `float(value)`.
- `_eval_single_node_via_graph(node, const_inputs) -> np.ndarray`: evaluates one node whose operands are all concrete NumPy arrays in `const_inputs` by constructing a single-node graph and running `eval_graph`.

Search the file for `# ---- Lesson 50: forge-algebraic-simplify ----` (or `forge-algebraic-simplify`) to find the section banner and your three stubs (`fold_constants`, `_simplify_once`, and `simplify_algebra`). The tests judge `fold_constants` and `simplify_algebra`; `_simplify_once` is a suggested helper stub.

## Mental model

Optimization passes expose new simplification opportunities for each other. Consider a graph containing `c = add(2.0, 3.0)`, `z = sub(c, 5.0)`, and `y = add(x, z)`:

1. **Constant folding** evaluates `c` to `5.0` and then `z` to `0.0` in topological order, replacing both ops with `const` nodes and letting DCE drop `2.0`, `3.0`, `5.0`, and `c`.
2. **Algebraic rewriting** now sees `add(x, 0.0)` and rewrites uses of `y` directly to `x`.
3. **Fixed-point iteration** repeats folding, algebraic rewriting, and CSE/DCE until a full pass makes no change. One pass is not enough when two nested permutes compose into the identity permutation `(0, 1, ...)`, which only becomes removable on the next sweep, or when CSE deduplicates two subexpressions `a` and `b` so `sub(a, b)` becomes `sub(a, a)`.

Two soundness guards prevent silent bugs during algebraic rewriting:

- **Shape and dtype preservation.** Rewriting `add(x, 0.0)` to `x` is valid only when `x` and `add(x, 0.0)` have the same shape and dtype. If `x` has dtype `int64` and the zero constant is `float32`, `add(x, 0.0)` promotes to `float32`, so replacing it with `x` would silently change the output dtype. The same applies when a scalar constant broadcasts a lower-rank operand to a larger shape.
- **IEEE 754 `NaN` and `Inf` safety.** In floating point, `inf * 0.0 = nan`, `nan * 0.0 = nan`, and `inf - inf = nan`. Rewriting `x * 0` or `x - x` to a zero constant changes the answer whenever `x` may contain `NaN` or `Inf`. Therefore `forge` disables those two rules by default (`assume_finite=False`) and enables them only when the caller explicitly passes `assume_finite=True`.

> [!CHECK Suppose `p1 = permute(x, dims=(1, 2, 0))` and `p2 = permute(p1, dims=(1, 0, 2))`. What single `dims` tuple is equivalent to `p2` applied directly to `x`?]
> `(2, 1, 0)`. After `p1`, output axis `0` is `x`'s axis `1`, output axis `1` is `x`'s axis `2`, and output axis `2` is `x`'s axis `0`. Applying `p2` picks `(p1[1], p1[0], p1[2]) = (2, 1, 0)`, which is `tuple(src_dims[d] for d in dims)`. Reversing the composition order to `dims[d] for d in src_dims` would give `(0, 2, 1)`, which is wrong.

## Specification

```python
def fold_constants(graph: Graph) -> Graph: ...
def simplify_algebra(
    graph: Graph,
    *,
    assume_finite: bool = False,
    max_iters: int = 16,
) -> Graph: ...
```

### `fold_constants(graph)`

- Returns a **new** `Graph` without mutating `graph`.
- Walks nodes in topological order, tracking the concrete NumPy array for every `const` node.
- For any non-`input` node with non-empty `inputs` where every input is already a known constant:
  - Evaluates the node with `_eval_single_node_via_graph`.
  - Maps the resulting NumPy dtype to `"bool"`, `"int64"`, or `"float32"`, converts to a contiguous array, and replaces the node with a `const` node having `inputs=()`, `attrs={"value": arr}`, and `type=TensorType.contiguous(arr.shape, dt)`.
- Runs `eliminate_dead_code` before returning so folded intermediate constants that are no longer needed are removed.

### `simplify_algebra(graph, *, assume_finite=False, max_iters=16)`

- Returns a **new** `Graph` without mutating `graph`.
- If every input in `graph.inputs` has `type is not None`, runs `infer_types` before the loop and after each iteration.
- Repeats up to `max_iters` iterations of constant folding, algebraic rewrites, and `eliminate_common_subexpressions`, stopping early once an iteration performs no rewrites and leaves the graph's node names, ops, and input tuples unchanged.
- Applies these algebraic rewrite rules (where "same shape and dtype" means the kept operand and the rewritten node have equal `shape` and `dtype` whenever both carry a `TensorType`):
  - **Additive identity:** `add(a, 0)` -> `a`, `add(0, b)` -> `b`, `sub(a, 0)` -> `a` (when same shape and dtype).
  - **Multiplicative and power identities:** `mul(a, 1)` -> `a`, `mul(1, b)` -> `b`, `div(a, 1)` -> `a`, `pow(a, 1)` -> `a` (when same shape and dtype). Non-commutative left constants (`0 - x`, `1 / x`, `1 ** x`) are never rewritten.
  - **Double negation:** `neg(neg(x))` -> `x`.
  - **Redundant and nested views:**
    - `reshape(x)` -> `x` when both have types with the same shape; `reshape(reshape(x, s1), s2)` -> `reshape(x, s2)`.
    - `permute(x, dims)` -> `x` when `dims == tuple(range(len(dims)))`; `permute(permute(x, src_dims), dims)` -> `permute(x, tuple(src_dims[d] for d in dims))`.
    - `expand(x)` -> `x` when both have types with the same shape.
    - `contiguous(contiguous(x))` -> `contiguous(x)`.
  - **Finite-only zero folds (only when `assume_finite=True` and `node.type is not None`):**
    - `mul(a, 0)` and `mul(0, b)` -> zero `const` with `node.type.shape` and `node.type.dtype`.
    - `sub(a, a)` -> zero `const` with `node.type.shape` and `node.type.dtype`.

## Example

Start from a 13-node graph with float32 input `x` of shape `(2, 3)` and constants `c2 = 2.0`, `c3 = 3.0`, `zero = 0.0`, `one = 1.0`:

- `c5 = add(c2, c3)` (constant subgraph)
- `t1 = add(x, zero)` -> `t2 = mul(t1, one)` -> `t3 = neg(t2)` -> `t4 = neg(t3)`
- `p1 = permute(t4, (1, 0))` -> `p2 = permute(p1, (1, 0))`
- `y = add(p2, c5)` with output `["y"]`

Running `simplify_algebra(g)`:

1. `fold_constants` evaluates `c5` to `const(5.0)` and removes `c2` and `c3`.
2. Identity rewrites collapse `t1 -> x`, `t2 -> x`, `t4 -> x`, and compose `p2` into `permute(x, (0, 1))`.
3. The next iteration eliminates the identity `permute(x, (0, 1)) -> x`, leaving 3 nodes total (`x`, `c5`, and `y = add(x, c5)`), with 1 compute node.
4. On `x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]`, `eval_graph` on both graphs returns `[[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]`.

## Constraints

- Neither `fold_constants` nor `simplify_algebra` may mutate the input graph.
- Simplified graphs must pass `validate()` and match the original graph's `eval_graph` outputs within `rtol=1e-4`, `atol=1e-6` (exact for `int64`, `bool`, and IEEE `NaN` positions when `assume_finite=False`).
- Cost checks enforce upper bounds on surviving node and compute-op counts after folding and fixed-point simplification.

## Why this matters

Model tracing and operator decomposition routinely leave behind constant scale factors (such as `1 / sqrt(d_k)`), identity casts, back-to-back transposes, and no-op reshapes. PyTorch's TorchInductor runs constant folding (`torch/_inductor/constant_folding.py`) and pattern-matcher algebraic rewrites (`torch/_inductor/fx_passes/post_grad.py`) to fixed point so downstream fusion and codegen never emit dead arithmetic or redundant memory passes.
