After this lesson, `forge` can infer exact shapes, row-major and non-contiguous view strides, and promoted dtypes for every node in an SSA graph and reject invalid shapes or dtypes with `ShapeError`. This lesson builds the static type checker of the `compiler-ir` module.

## What is already in your file

Your file includes the SSA IR (`Graph`, `Node`, `TensorType`, `contiguous_strides`, `GraphError`, op sets) and `from_fx`, plus three given definitions for this lesson:

- `ShapeError`: a subclass of `GraphError` raised for all shape, rank, stride, and dtype mismatches.
- `_DTYPE_RANK = {"bool": 0, "int64": 1, "float32": 2}` and `_RANK_TO_DTYPE = ("bool", "int64", "float32")`: lookup tables encoding the IR dtype promotion order.

Search the file for `forge-shape-inference` to find the section banner and your six stubs (`promote_dtype`, `broadcast_shapes`, `infer_matmul_shape`, `infer_reduce_shape`, `infer_view_type`, and `infer_types`).

## Mental model

Compiler passes need static metadata on every node without running the graph. A `TensorType(shape, strides, dtype)` records three static facts:

1. **Logical `shape`:** the extent of each axis.
2. **Physical `strides`:** how many elements to step in backing storage to advance by 1 along each axis. Compute ops (`add`, `sum`, `matmul`, `contiguous`, and `reshape`) produce contiguous tensors (`TensorType.contiguous(shape, dtype)`), whereas view ops transform input strides directly:
   - `permute(dims)` reorders both `shape` and `strides` by `dims`.
   - `slice(starts, stops, steps)` multiplies each axis stride by its positive `step`.
   - `expand(shape)` sets stride to `0` on every prepended axis and every size-1 axis stretched to a new size, keeping original strides on unchanged axes.
3. **Promoted `dtype`:** binary arithmetic follows `bool < int64 < float32`, `div` and `matmul` and transcendental unary ops produce `float32`, comparisons produce `bool`, and `sum` promotes `bool` to `int64`.

> [!CHECK Suppose `x` has `shape=(1, 4)` and `strides=(4, 1)`. After `expand` to shape `(2, 3, 4)`, what are the resulting `shape` and `strides`?]
> `shape=(2, 3, 4)` and `strides=(0, 0, 1)`. Axis 0 is prepended, so it gets stride `0`. Axis 1 was size `1` and expanded to `3`, so its stride becomes `0`. Axis 2 stayed size `4`, so it keeps its input stride `1`.

## Specification

Implement the six functions below. All shape, rank, view, or dtype errors raise `ShapeError`.

```python
def promote_dtype(a: str, b: str) -> str: ...
def broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]: ...
def infer_matmul_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]: ...
def infer_reduce_shape(
    shape: tuple[int, ...],
    dim: int | tuple[int, ...] | None,
    keepdim: bool,
) -> tuple[int, ...]: ...
def infer_view_type(in_type: TensorType, op: str, attrs: dict[str, Any]) -> TensorType: ...
def infer_types(graph: Graph) -> Graph: ...
```

### Helper rules

- **`promote_dtype(a, b)`:** raises `ShapeError` if `a` or `b` is not in `_DTYPE_RANK`. Returns the higher-ranked dtype under `bool < int64 < float32`.
- **`broadcast_shapes(a, b)`:** right-aligns `a` and `b` by left-padding the shorter shape with `1`s. For each aligned pair `(da, db)`: if `da == db`, output `da`; if `da == 1`, output `db`; if `db == 1`, output `da`; otherwise raise `ShapeError`.
- **`infer_matmul_shape(a, b)`:** matches PyTorch `torch.matmul`:
  - Either shape 0-D (`len == 0`): raise `ShapeError`.
  - 1-D @ 1-D: `(K,) @ (K,) -> ()`.
  - 1-D @ N-D ($N \ge 2$): `(K,) @ (..., K, M) -> (..., M)`.
  - N-D @ 1-D ($N \ge 2$): `(..., M, K) @ (K,) -> (..., M)`.
  - N-D @ M-D ($N, M \ge 2$): requires `a[-1] == b[-2]`, broadcasts `a[:-2]` and `b[:-2]`, and returns `(*batch, a[-2], b[-1])`.
  - Any contracting mismatch raises `ShapeError`.
- **`infer_reduce_shape(shape, dim, keepdim)`:**
  - If `dim is None`: return `(1,) * len(shape)` when `keepdim=True`, else `()`.
  - If `dim` is an `int` or tuple of `int`s: normalize each negative axis via `d + len(shape)`. Raise `ShapeError` if any normalized axis is outside `[0, len(shape))` or appears more than once. Replace reduced axes with `1` if `keepdim=True`, or drop them if `keepdim=False`.
- **`infer_view_type(in_type, op, attrs)`:**
  - `reshape`: reads `attrs["shape"]`. Allows at most one `-1` and no values `< -1`. When `-1` is present, lets `known` be the product of non-negative dims and requires `known > 0` and `in_type.numel % known == 0`, filling `-1` with `in_type.numel // known`. Verifies `prod(target) == in_type.numel` and returns `TensorType.contiguous(target, in_type.dtype)`.
  - `permute`: reads `attrs["dims"]`. Must have length `len(shape)`, normalize negative dims, and form a permutation of `range(len(shape))`. Returns `TensorType(permuted_shape, permuted_strides, in_type.dtype)`.
  - `slice`: reads `starts`, `stops`, `steps`, each of length `len(shape)`. Every `step` must be `> 0`. For each axis `(dim_sz, st, sp, step, stride)`, normalizes `(s, e, stp) = slice(st, sp, step).indices(dim_sz)`, sets length `max(0, (e - s + stp - 1) // stp)`, and sets stride `stride * stp`.
  - `expand`: reads `attrs["shape"]`, which must have length `>= len(shape)`. Let `pad = len(target) - len(shape)`. For prepended axes `i < pad`, `target[i] < 0` raises `ShapeError`; otherwise append `(target[i], 0)`. For aligned axes `i >= pad` with source `(src_d, src_st)`: `target[i] < -1` raises `ShapeError` even when `src_d == 1`; if `target[i] == -1` or `target[i] == src_d`, keep `(src_d, src_st)`; else if `src_d == 1`, append `(target[i], 0)`; else raise `ShapeError`.
  - Any other `op` raises `ShapeError`.

### Whole-graph inference: `infer_types(graph)`

Validates `graph`, walks `graph.topo_sort()`, sets `node.type` in place on every node, and returns `graph`:

- `input`: must already have `node.type is not None`, else raise `ShapeError`.
- `const`: if `node.type is None`, infers contiguous `TensorType` from `attrs["value"]` (`bool`, `int64`, or `float32`).
- `UNARY_OPS`: contiguous with input shape; preserves dtype for `neg` and `relu`, else `"float32"`.
- `BINARY_OPS`: contiguous with `broadcast_shapes(ta.shape, tb.shape)`. Dtype is `"bool"` for `gt`, `lt`, `eq`; `"float32"` for `div`; `promote_dtype(ta.dtype, tb.dtype)` otherwise.
- `where`: requires `cond.dtype == "bool"` (else `ShapeError`); broadcasts all three operand shapes and promotes the two value dtypes.
- `REDUCE_OPS`: contiguous with `infer_reduce_shape(in_t.shape, dim, keepdim)`. For `sum`, `"bool"` promotes to `"int64"`; otherwise dtype matches input.
- `matmul`: contiguous with `infer_matmul_shape(ta.shape, tb.shape)` and dtype `"float32"`.
- `VIEW_OPS`: `infer_view_type(in_t, op, node.attrs)`.
- `contiguous`: `TensorType.contiguous(in_t.shape, in_t.dtype)`.

## Example

Given inputs `x` with `shape=(2, 3, 4), dtype="float32"` and `bias` with `shape=(1, 4), dtype="int64"`, build:

- `xt = permute(x, dims=(0, 2, 1))`
- `eb = expand(bias, shape=(2, 3, 4))`
- `sum_xb = add(x, eb)`
- `red = sum(sum_xb, dim=-1, keepdim=True)`
- `mm = matmul(x, xt)`

Calling `infer_types(graph)` populates:

| node | op | shape | strides | dtype |
|---|---|---|---|---|
| `x` | `input` | `(2, 3, 4)` | `(12, 4, 1)` | `float32` |
| `bias` | `input` | `(1, 4)` | `(4, 1)` | `int64` |
| `xt` | `permute` | `(2, 4, 3)` | `(12, 1, 4)` | `float32` |
| `eb` | `expand` | `(2, 3, 4)` | `(0, 0, 1)` | `int64` |
| `sum_xb` | `add` | `(2, 3, 4)` | `(12, 4, 1)` | `float32` |
| `red` | `sum` | `(2, 3, 1)` | `(3, 1, 1)` | `float32` |
| `mm` | `matmul` | `(2, 3, 3)` | `(9, 3, 1)` | `float32` |

## Constraints

- Every inferred shape, stride tuple, and dtype must match exactly.
- Every invalid shape, axis, view parameter, missing input type, or non-bool `where` condition must raise `ShapeError`.
- `infer_types(graph)` mutates `node.type` in place and returns the same `graph` instance.

## Why this matters

PyTorch's `FakeTensor` propagation (`torch/_subclasses/fake_tensor.py`) and meta-device kernels run shape, stride, and dtype inference across an entire FX graph without allocating storage. Accurate static strides tell view folding when a reshape needs a copy, tell memory planning exact buffer byte sizes, and let GPU codegen drop stride-0 broadcast terms before emitting a single shader instruction.
