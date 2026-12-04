After this lesson, `forge` lowers any zero-copy `ViewDescriptor` (broadcast, permuted, sliced, or contiguous) into a simplified WGSL `u32` affine index expression over a 1-D thread index and safely evaluates lowered expressions on CPU for verification. This lesson opens the `compiler-codegen` module.

## What is already in your file

Your file includes `ShapeError`, `ViewDescriptor` (with fields `offset`, `shape`, `strides`, `dtype`, property `numel`, and methods `contiguous`, `is_contiguous`, `coalesce_axes`, `compose_permute`, `compose_slice`, and `compose_expand`), and the full `compiler-ir` and `fusion-and-memory` pipeline.

Search the file for `# ---- Lesson 160: forge-index-lowering` to find your three stubs (`lower_broadcast_view`, `lower_index_expr`, and `eval_index_expr`).

## Mental model

A 1-D GPU kernel iterates over a flattened output index `idx` in `0 .. numel - 1`. Each input operand arrives as a `ViewDescriptor(offset, shape, strides)` folded from zero-copy view ops (`permute`, `slice`, `expand`, compatible `reshape`). Rather than materializing contiguous copies, the compiler lowers the view directly into an integer expression mapping `idx` to a flat storage offset.

To convert a flat row-major index `idx` into multi-dimensional coordinates for coalesced shape $(S_0, S_1, \dots, S_{k-1})$, define for each axis $d$:

- $\text{tail}_d = \prod_{j=d+1}^{k-1} S_j$ (elements per increment along axis $d$)
- $\text{head}_d = \prod_{j=0}^{d-1} S_j$ (number of outer slices before axis $d$)

Then coordinate $c_d = (\text{idx} \mathbin{//} \text{tail}_d) \bmod S_d$, matching TorchInductor's `ModularIndexing(idx, tail_d, S_d)`. Four compile-time simplifications strip unnecessary integer divisions and modulos from inner loops:

1. **Scalar and empty views.** If `numel <= 1` or `shape` is empty, every thread reads the constant `f"{view.offset}u"`.
2. **Contiguous collapse.** If `view.is_contiguous()` (or `view.coalesce_axes().is_contiguous()`), the view traverses storage sequentially: emit `linear_var` when `offset == 0` or `f"({offset}u + {linear_var})"` otherwise, with zero `/` or `%` operations.
3. **Axis coalescing and dead-axis pruning.** Calling `view.coalesce_axes()` merges adjacent contiguous axes first. Any axis with `size <= 1` or `stride == 0` (from broadcasting) contributes nothing and is dropped. If every axis is dropped and `offset == 0`, return `"0u"`.
4. **Boundary coordinate simplification.** For each surviving axis $d$:
   - If `head_d == 1` and `tail_d == 1`, `coord` is just `linear_var`.
   - If `head_d == 1` (outermost surviving axis), `idx // tail_d` is already below `S_d`, so drop the `% S_d` and emit `(idx / {tail_d}u)`.
   - If `tail_d == 1` (innermost axis), drop the division and emit `(idx % {S_d}u)`.
   - Otherwise emit `((idx / {tail_d}u) % {S_d}u)`.
   - Multiply by `stride_d` only when `stride_d != 1`.

> [!CHECK A tensor of shape `(1, 4)` with strides `(4, 1)` is broadcast to `(3, 2, 4)`. What are its broadcast strides, and what simplified WGSL expression does `lower_index_expr` emit for `linear_var = "idx"`?]
> Broadcasting prepends one stride-0 axis and turns the size-1 axis into stride 0, giving shape `(3, 2, 4)` and strides `(0, 0, 1)`. Dropping both stride-0 axes leaves only the last axis (`size = 4`, `tail = 1`, `stride = 1`), so `lower_index_expr` emits `(idx % 4u)` with zero integer divisions.

## Specification

```python
def lower_broadcast_view(
    src_view: ViewDescriptor,
    target_shape: tuple[int, ...],
) -> ViewDescriptor: ...

def lower_index_expr(view: ViewDescriptor, linear_var: str = "idx") -> str: ...

def eval_index_expr(expr: str, idx: int, linear_var: str = "idx") -> int: ...
```

### `lower_broadcast_view(src_view, target_shape)`

- Aligns `src_view` onto `target_shape` using stride-0 broadcasting.
- If `src_view.shape == target_shape`, returns `src_view`.
- Otherwise delegates to `src_view.compose_expand(target_shape)`, returning a `ViewDescriptor` with `shape == target_shape` and stride `0` on all broadcast axes.
- Raises `ShapeError` if `src_view.shape` cannot broadcast to `target_shape`.

### `lower_index_expr(view, linear_var="idx")`

- Emits a valid WGSL `u32` integer expression string (integer constants carry the `u` suffix, operators are `+`, `*`, `/`, `%`, and the index variable is `linear_var`).
- Scalar or empty views (`view.numel <= 1` or `not view.shape`) return `f"{view.offset}u"`.
- Contiguous views (either directly or after `view.coalesce_axes()`) emit no `/`, `%`, or `*` operations: `linear_var` when `offset == 0`, or `f"({offset}u + {linear_var})"` when `offset != 0`.
- Non-contiguous views coalesce adjacent contiguous axes via `view.coalesce_axes()`, drop every axis with `size <= 1` or `stride == 0` (never emitting `* 0u`), omit redundant divisions (`tail == 1`), redundant modulos (`head == 1`), and unit multiplications (`stride == 1`), and include `f"{offset}u"` only when `offset != 0`.
- If all axes are dropped and `offset == 0`, returns `"0u"`.
- For every integer `idx` in `0 .. view.numel - 1`, evaluating the returned expression must equal the exact strided storage offset `view.offset + sum(coord_d * view.strides[d])`.

### `eval_index_expr(expr, idx, linear_var="idx")`

- Safely evaluates a WGSL `u32` index expression `expr` at non-negative integer `idx` without calling Python's `eval`.
- Strips WGSL `u` suffixes from integer literals (for example `16u` becomes `16`) and treats `/` as integer floor division `//`.
- Parses with `ast.parse(..., mode="eval")` and allows only:
  - integer constants (`int`),
  - the single variable name matching `linear_var`,
  - binary operators `+`, `-`, `*`, `//`, and `%`.
- Raises `ValueError` for any unsupported AST node (such as function calls, attributes, power `**`, bitwise operators, or any variable name other than `linear_var`).
- Returns a Python `int`.

## Example

Four views lowered with `linear_var = "idx"`:

1. **Contiguous `(4, 8)` with `offset = 0`:**
   - `lower_index_expr` returns `"idx"`.
   - Values for `idx = 0..7`: `[0, 1, 2, 3, 4, 5, 6, 7]`.
2. **Contiguous `(4, 8)` with `offset = 16`:**
   - `lower_index_expr` returns `"(16u + idx)"`.
   - Values for `idx = 0..7`: `[16, 17, 18, 19, 20, 21, 22, 23]`.
3. **Permuted `(2, 3, 4).compose_permute((0, 2, 1))` -> shape `(2, 4, 3)`, strides `(12, 1, 4)`:**
   - `tails = [12, 3, 1]`, `heads = [1, 2, 8]`.
   - `lower_index_expr` returns `"((idx / 12u) * 12u) + ((idx / 3u) % 4u) + ((idx % 3u) * 4u)"`.
   - Values for `idx = 0..7`: `[0, 4, 8, 1, 5, 9, 2, 6]`.
4. **Broadcast `(1, 4)` onto `(3, 2, 4)` -> strides `(0, 0, 1)`:**
   - `lower_broadcast_view` produces `ViewDescriptor(0, (3, 2, 4), (0, 0, 1))`.
   - `lower_index_expr` drops both stride-0 axes and returns `"(idx % 4u)"`.
   - Values for `idx = 0..7`: `[0, 1, 2, 3, 0, 1, 2, 3]`.

## Constraints

- `lower_index_expr` is judged by exact offset agreement on every element of the view and by the simplification invariants (no `/`, `%`, or `*` on contiguous views; no `* 0u` for stride-0 axes; constant expression for all-stride-0 or scalar views). Equivalent parenthesization or addition order is accepted.
- `eval_index_expr` must return a Python `int` and must raise `ValueError` on unsafe or unsupported expressions.
- All view inputs have non-negative offsets, shapes, and strides.

## Why this matters

Every fused kernel in TorchInductor flattens a multi-dimensional loop nest into a single linear GPU thread index and maps that index onto arbitrarily permuted, sliced, or broadcast inputs through `ModularIndexing(a, b, c)` (`torch/utils/_sympy/functions.py`). Simplifying contiguous views, coalescing adjacent dimensions, and pruning broadcast terms removes costly integer division and modulo instructions from the GPU inner loop while avoiding separate copy kernels.
