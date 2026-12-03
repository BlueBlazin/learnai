## The idea

Zero-copy views separate a tensor's logical shape from its physical storage layout `(offset, strides)`. Folding view chains rests on two geometric facts:

1. **Affine stride composition.** `permute` reorders `(shape, strides)`, `slice` shifts `offset` by `start * stride` and scales strides by `step`, and `expand` sets stride `0` on broadcast axes. None of these touches storage.
2. **Axis coalescing for zero-copy `reshape`.** Dropping size-1 axes and merging adjacent axes whenever `outer_stride == inner_size * inner_stride` produces the minimal sequence of independent contiguous chunks `(c_size, c_stride)`. A target `reshape` is zero-copy if and only if its non-1 dimensions partition each chunk cleanly by exact division. When a target dimension crosses a stride discontinuity between chunks, no single stride can represent it, so `fold_views` inserts one `contiguous` copy node right before that `reshape`.
3. **Zero-offset check for `contiguous` elision.** A row slice like `x[1:3, :]` is row-major contiguous (`is_contiguous() == True`) but starts at `offset > 0`. Eliding `contiguous` requires both `in_view.is_contiguous()` and `in_view.offset == 0` so downstream kernels expecting a zero-offset materialized buffer never read from the wrong base offset.

## Reference solution (Python)

```python
class ViewDescriptor:
    def coalesce_axes(self) -> ViewDescriptor:
        if self.numel == 0:
            return ViewDescriptor(self.offset, (0,), (1,), self.dtype)
        if not self.shape:
            return self
        dims: list[tuple[int, int]] = []
        for size, stride in zip(self.shape, self.strides):
            if size == 1:
                continue
            if dims and dims[-1][1] == size * stride:
                prev_sz, _ = dims[-1]
                dims[-1] = (prev_sz * size, stride)
            else:
                dims.append((size, stride))
        if not dims:
            return ViewDescriptor(self.offset, (1,), (1,), self.dtype)
        return ViewDescriptor(
            offset=self.offset,
            shape=tuple(s for s, _ in dims),
            strides=tuple(st for _, st in dims),
            dtype=self.dtype,
        )
```

`try_compose_reshape` resolves any `-1` dimension, handles empty/0-D/single-element views, then walks `new_shape` against the coalesced chunks, dividing `c_rem` by each non-1 target axis and assigning strides right-to-left once `c_rem == 1` (or returning `None` on mismatch). `fold_views` runs `infer_types` on a clone, tracks `views`, `roots`, and `remap` in topological order, elides `contiguous` only when `in_view.is_contiguous() and in_view.offset == 0`, and inserts a `contiguous` copy node (carrying `source_view` and `source_root`) only when `try_compose_reshape` returns `None`.

## Common mistakes

- **Eliding `contiguous` when `offset != 0`** (`ignores_offset_in_elision`): drops a required materialization after a contiguous slice such as `x[1:3, :]`.
- **Requiring full contiguity for `reshape`** (`always_copies_noncontiguous_reshape`): inserts unnecessary `contiguous` copies when splitting or unsqueezing inside a non-contiguous view's coalesced chunks (such as reshaping permuted `(2, 4, 3)` to `(2, 2, 2, 3)`).
- **Skipping stride-boundary checks in `try_compose_reshape`** (`never_inserts_contiguous_copy`): assumes contiguous strides for every reshape and omits the required `contiguous` copy before incompatible reshapes.
- **Forgetting to update `offset` in `compose_slice`** (`slice_forgets_offset`): leaves `offset` at `0` on non-zero slice starts, pointing to the wrong elements in storage.
- **Keeping non-zero strides in `compose_expand`** (`expand_keeps_nonzero_stride`): fails to set stride `0` when stretching a size-1 axis, reading out of bounds instead of broadcasting.
- **Checking strides on size-1 axes in `is_contiguous`** (`is_contiguous_fails_size_one`): falsely reports views with arbitrary strides on size-1 axes as non-contiguous.

## Complexity

Each `ViewDescriptor` method runs in $O(r)$ time where $r = \text{len}(\text{shape})$ is the tensor rank. `fold_views` runs in $O((V + E) + V \cdot r_{\max})$ time over the graph.

## In the wild

PyTorch 2.15 implements strided reshape compatibility in `c10/core/TensorImpl.cpp` and `aten/src/ATen/TensorUtils.cpp` (`computeStride`), while TorchInductor folds symbolic view chains and coalesces axes in `torch/_inductor/ir.py` (`View.create`, `ReinterpretView`, and `ModularIndexing` lowering).

**The same.** Both `forge` and PyTorch coalesce adjacent axes where `outer_stride == inner_size * inner_stride`, ignore strides on size-1 axes for contiguity, set stride `0` on expanded axes, and only materialize a contiguous copy when a reshape cannot partition the coalesced chunks.

**Different.** PyTorch's `computeStride` and Inductor's `View` also handle dynamic symbolic sizes and strides (via `ShapeEnv` and SymPy divisibility proofs), whereas `forge-view-folding` folds concrete integer descriptors first before introducing symbolic dimensions in the next lesson.
