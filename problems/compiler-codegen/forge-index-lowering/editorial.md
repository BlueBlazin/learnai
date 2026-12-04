## The idea

When `forge` fuses a chain of elementwise ops over permuted, sliced, or broadcast tensors, each operand is represented by a `ViewDescriptor(offset, shape, strides)` rather than a materialized copy. Inside the generated WGSL shader, every thread owns one flat 1-D index `idx` in `0 .. numel - 1`. Lowering a view means turning `idx` into the exact flat storage offset `offset + sum(coord_d * stride_d)` with as few integer divisions and modulos as possible.

Three steps keep the generated arithmetic minimal:

1. **Broadcast alignment (`lower_broadcast_view`).** Expand any lower-rank or size-1 source axes onto the kernel's iteration shape with stride `0`, so every operand shares the same coordinate domain.
2. **Coalescing and fast-path collapse (`lower_index_expr`).** Coalesce adjacent contiguous dimensions (`view.coalesce_axes()`). If the result is scalar or contiguous, emit a constant or `offset + idx` with no division or modulo at all.
3. **Boundary-simplified `ModularIndexing`.** For remaining non-contiguous axes, drop every size-1 and stride-0 axis. For each surviving axis $d$ with $\text{head}_d = \prod_{j<d} S_j$ and $\text{tail}_d = \prod_{j>d} S_j$, omit `% S_d` when $\text{head}_d = 1$ and omit `/ tail_d` when $\text{tail}_d = 1$.

Because `eval_index_expr` evaluates expressions produced by compiler passes, it uses `ast.parse` with an explicit allow-list of integer arithmetic nodes instead of Python's `eval`, ensuring `/` performs integer floor division and rejecting arbitrary code.

## Reference solution (Python)

```python
def lower_broadcast_view(
    src_view: ViewDescriptor,
    target_shape: tuple[int, ...],
) -> ViewDescriptor:
    if src_view.shape == target_shape:
        return src_view
    return src_view.compose_expand(target_shape)


def lower_index_expr(view: ViewDescriptor, linear_var: str = "idx") -> str:
    if view.numel <= 1 or not view.shape:
        return f"{view.offset}u"
    if view.is_contiguous():
        return linear_var if view.offset == 0 else f"({view.offset}u + {linear_var})"

    c = view.coalesce_axes()
    if c.is_contiguous():
        return linear_var if c.offset == 0 else f"({c.offset}u + {linear_var})"

    ndim = len(c.shape)
    tails = [1] * ndim
    running = 1
    for d in range(ndim - 1, -1, -1):
        tails[d] = running
        running *= c.shape[d]

    heads = [1] * ndim
    running = 1
    for d in range(ndim):
        heads[d] = running
        running *= c.shape[d]

    terms: list[str] = []
    if c.offset != 0:
        terms.append(f"{c.offset}u")

    for d in range(ndim):
        size = c.shape[d]
        stride = c.strides[d]
        if size <= 1 or stride == 0:
            continue
        head = heads[d]
        tail = tails[d]
        if head == 1 and tail == 1:
            coord = linear_var
        elif head == 1:
            coord = f"({linear_var} / {tail}u)"
        elif tail == 1:
            coord = f"({linear_var} % {size}u)"
        else:
            coord = f"(({linear_var} / {tail}u) % {size}u)"
        if stride == 1:
            terms.append(coord)
        else:
            terms.append(f"({coord} * {stride}u)")

    if not terms:
        return "0u"
    return " + ".join(terms)
```

## Common mistakes

- **Dropping `view.offset`** (`drops_offset`): works on freshly created tensors with `offset == 0`, but produces wrong addresses on every sliced view or sub-tensor.
- **Emitting `* 0u` for broadcast axes** (`keeps_broadcast_terms`): computes unused divisions and modulos on broadcast dimensions instead of skipping `stride == 0` axes.
- **Skipping contiguous collapse** (`no_contiguous_collapse`): emits division and modulo chains even when the view is contiguous, wasting GPU integer ALU cycles.
- **Dividing by `heads[d]` instead of `tails[d]`** (`wrong_tail_divisor`): swaps outer and inner coordinate extraction on non-symmetric shapes.
- **Using float division in `eval_index_expr`** (`eval_uses_float_div`): fails to rewrite WGSL `/` to Python `//`, returning floats and breaking nested `%` arithmetic.
- **Using unsafe `eval()` in `eval_index_expr`** (`eval_allows_unsafe_calls`): evaluates arbitrary Python calls or attributes instead of rejecting unsupported AST nodes with `ValueError`.

## Complexity

Let $R$ be the tensor rank (`len(view.shape)`). `lower_broadcast_view` and `lower_index_expr` both run in $O(R)$ time and $O(R)$ space. `eval_index_expr` runs in $O(|E|)$ time where $|E|$ is the length of the expression string.

## In the wild

TorchInductor lowers flattened loop indices into strided view addresses using `ModularIndexing(a, b, c)` defined in `torch/utils/_sympy/functions.py` (representing `(a // b) % c` for non-negative integers) and view-to-index rewrites in `torch/_inductor/ir.py`. During lowering, `IndexPropagation` (`torch/_inductor/index_propagation.py`) attaches `ValueRanges(0, upper_bound - 1)` to each loop variable so SymPy can cancel common factors (`safe_gcd(base, divisor)`), drop additive terms divisible by `modulus * divisor`, and fold redundant modulos out of inner GPU loops.

**The same.** Both `forge` and TorchInductor flatten multi-dimensional loops to a single linear index, decompose coordinates via `(idx // tail) % size`, drop stride-0 broadcast terms, and fold contiguous views directly to `offset + idx`.

**Different.** TorchInductor represents index expressions symbolically with SymPy and simplifies across dynamic `SymInt` extents, whereas `forge-index-lowering` emits static WGSL `u32` expressions directly from concrete `ViewDescriptor` metadata (and the next lesson moves strides and divisors into uniform fields for dynamic-shape reuse).
