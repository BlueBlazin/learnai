## The idea

Static type inference propagates `TensorType(shape, strides, dtype)` across every node of an SSA graph in topological order without allocating or running any tensors. Separating compute ops (which allocate contiguous outputs) from view ops (which transform strides directly) gives downstream passes exact layout information:

- **Broadcasting is right-aligned.** Shorter shapes are padded on the left with `1`s so trailing axes pair up first.
- **View ops track exact strides.** `permute` reorders `strides` alongside `shape`; `slice` multiplies each axis stride by its positive step; `expand` assigns stride `0` to every prepended or stretched size-1 axis while keeping the original stride on unchanged axes. Only `reshape` and `contiguous` produce fresh contiguous strides.
- **Dtype promotion follows `bool < int64 < float32`.** Comparisons always return `bool`, `div`/`matmul`/transcendental unary ops return `float32`, `where` requires a `bool` condition, and `sum` on `bool` promotes to `int64`.

## Reference solution (Python)

`promote_dtype` looks up `_DTYPE_RANK` and indexes `_RANK_TO_DTYPE[max(...)]`. `broadcast_shapes` pads on the left and checks each pair `(da, db)` for equality or a `1`. `infer_view_type` computes view strides directly:

```python
if op == "permute":
    raw_dims = attrs["dims"]
    ndim = len(shape)
    if len(raw_dims) != ndim:
        raise ShapeError(f"permute dims {raw_dims} do not match rank {ndim}")
    dims = tuple(d if d >= 0 else ndim + d for d in raw_dims)
    if sorted(dims) != list(range(ndim)):
        raise ShapeError(f"permute dims {raw_dims} are not a valid permutation")
    return TensorType(
        shape=tuple(shape[d] for d in dims),
        strides=tuple(strides[d] for d in dims),
        dtype=dtype,
    )
```

For `slice`, `slice(st, sp, step).indices(dim_sz)` handles negative bounds and out-of-range clamping identically to Python/PyTorch, yielding `length = max(0, (e - s + stp - 1) // stp)` and `stride * stp`. For `expand`, leading axes get stride `0` (rejecting `-1`), while aligned axes preserve `(src_d, src_st)` when `target in (-1, src_d)` and use `(target, 0)` when `src_d == 1`. `infer_types` validates the graph, visits `topo_sort()` once, populates `node.type` in place, and returns `graph`.

## Common mistakes

- **Left-aligned broadcasting** (`broadcast_left_aligned`): padding shorter shapes on the right breaks `(2, 1, 4) + (3, 1)` and `(4,) + (2, 3, 4)`.
- **Emitting contiguous strides for `permute`** (`permute_contiguous_strides`): erases non-contiguity information that view folding and codegen depend on.
- **Emitting contiguous strides for `expand`** (`expand_nonzero_stride`): loses the stride-0 broadcast signature on expanded and prepended axes.
- **Ignoring slice `step` in stride propagation** (`slice_ignores_step_stride`): leaves strided slices (`x[:, ::2, :]`) with unit stride instead of `stride * step`.
- **Allowing non-bool conditions in `where`** (`where_allows_non_bool_cond`): silently accepts `int64` or `float32` masks instead of raising `ShapeError`.
- **Keeping `bool` dtype on `sum(bool)`** (`sum_bool_keeps_bool`): disagrees with PyTorch and `eval_graph`, which promote boolean sums to `int64`.

## Complexity

Each helper runs in $O(r)$ time where $r$ is tensor rank. `infer_types` visits every node once in topological order, running in $O(V \cdot r_{\max} + E)$ time.

## In the wild

PyTorch 2.15 propagates static shape, stride, and dtype metadata through `torch/_subclasses/fake_tensor.py` (`FakeTensorMode`) and `torch/fx/passes/shape_prop.py` (`ShapeProp`).

**The same.** Both `forge.infer_types` and PyTorch's `FakeTensor` propagation walk an FX/SSA graph in topological order without touching real data, apply right-aligned broadcasting, transform strides across `permute`/`slice`/`expand` views, and enforce strict dtype rules (`where` condition must be `bool`, `sum` on `bool` returns `int64`).

**Different.** Rather than maintaining a hand-written switch over ops, PyTorch's `FakeTensorMode` dispatches every ATen op to its meta kernel (`torch/_meta_registrations.py`) so the same shape/stride code runs for eager meta tensors and `torch.compile`, and additionally tracks storage aliasing and symbolic `SymInt` dimensions (which we add in `forge-symbolic-shapes`).
