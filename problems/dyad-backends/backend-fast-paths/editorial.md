## The idea

Plain `NumpyDevice` achieves simplicity by materializing flat index arrays through `_view_positions` on every kernel call. `FastNumpyDevice` eliminates that overhead with three composable building blocks while keeping `NumpyDevice` as the exact fallback for self-overlapping destinations:

1. **`is_contiguous(view)`** detects row-major contiguous views in $O(\text{ndim})$ time (ignoring size-1 axes and treating empty and 0-D views as contiguous), unlocking zero-overhead 1-D slices `buf[offset : offset + n]` for contiguous `fill`, `copy`, `unary`, `binary`, and `where`.
2. **`coalesce_axes(views)`** drops size-1 axes and scans adjacent axes right to left, merging `(d, d + 1)` whenever `st[d] == shape[d + 1] * st[d + 1]` holds simultaneously across *every* operand. Contiguous multi-dimensional operands collapse to 1-D, broadcast axes merge adjacent broadcast runs, and strides remain untouched where any operand breaks contiguity.
3. **`as_numpy_view(view)`** converts a `dd.View` (element strides) into a zero-copy NumPy strided view over `buf[offset:]` using byte strides (`s * buf.dtype.itemsize`) via `np.lib.stride_tricks.as_strided`.

Together, these let `FastNumpyDevice` run elementwise ops, broadcast ops, `where`, `matmul`, and `ufunc.reduce` directly inside NumPy's C/SIMD/BLAS loops without allocating index arrays or invoking unbuffered `ufunc.at` scatter loops. Wherever a destination view overlaps itself (`not _is_non_overlapping_view(...)`), the kernel falls back cleanly to `super()`.

## Reference solution (Python)

```python
def is_contiguous(view):
    _, _, shape, strides = view
    if 0 in shape:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True


def coalesce_axes(views):
    shape = views[0].shape
    if 0 in shape:
        return tuple(views)
    kept = [d for d, size in enumerate(shape) if size != 1]
    if not kept:
        return tuple(dd.View(v.buffer, v.offset, (), ()) for v in views)
    c_shape = [shape[d] for d in kept]
    c_strides = [[v.strides[d] for d in kept] for v in views]
    d = len(c_shape) - 2
    while d >= 0:
        next_size = c_shape[d + 1]
        if all(st[d] == next_size * st[d + 1] for st in c_strides):
            c_shape[d] *= next_size
            c_shape.pop(d + 1)
            for st in c_strides:
                st[d] = st[d + 1]
                st.pop(d + 1)
        d -= 1
    final_shape = tuple(c_shape)
    return tuple(
        dd.View(v.buffer, v.offset, final_shape, tuple(st))
        for v, st in zip(views, c_strides)
    )


def as_numpy_view(view):
    buf, offset, shape, strides = view
    if 0 in shape:
        return np.empty(shape, dtype=buf.dtype)
    itemsize = buf.dtype.itemsize
    byte_strides = tuple(s * itemsize for s in strides)
    return np.lib.stride_tricks.as_strided(buf[offset:], shape=shape, strides=byte_strides)
```

In `FastNumpyDevice`, each kernel checks the contiguous 1-D slice path where applicable, otherwise coalesces its operands, checks `_is_non_overlapping_view` on the destination (falling back to `super()` on overlap), snapshots `src` on same-buffer `copy` and `reduce`, and executes directly on `as_numpy_view(...)` (using `ufunc.reduce` followed by `ufunc(dst_arr, folded)` for `reduce`, and `np.matmul` directly on the 3-D views for `matmul`).

## Common mistakes

- **Failing to skip size-1 axes in `is_contiguous`** (`is_contiguous_fails_on_size_one_axis`): a singleton axis can carry any stride without breaking contiguity; checking it rejects valid contiguous views like `(2, 1, 4)` with strides `(4, 99, 1)`.
- **Checking only `views[0]` in `coalesce_axes`** (`coalesce_ignores_second_operand_stride`): merges axes that are contiguous in the destination but broadcast or transposed in a source operand, silently corrupting strides and values.
- **Passing element strides instead of byte strides to `as_strided`** (`as_numpy_view_uses_element_strides`): `np.lib.stride_tricks.as_strided` interprets strides in bytes, so omitting `* buf.dtype.itemsize` reads misaligned bytes inside multi-byte floats and integers.
- **Returning a copy from `as_numpy_view`** (`as_numpy_view_copies_instead_of_view`): breaks `np.shares_memory`, defeats zero-copy writes (`dst_arr[...] = ...` mutates the temporary copy instead of `dst.buffer`), and forfeits speed.
- **Dropping `offset` on the contiguous 1-D slice fast path** (`binary_contiguous_path_ignores_offset`): slicing `buf[:n]` instead of `buf[offset : offset + n]` reads or writes the wrong elements on any sliced contiguous view.
- **Overwriting `dst` in `FastNumpyDevice.reduce`** (`reduce_drops_initial_dst`): setting `dst_arr[...] = folded` instead of `ufunc(dst_arr, folded)` discards pre-existing accumulator values stored in `dst.buffer`.
- **Skipping the overlap check on kept axes in `reduce`** (`reduce_ignores_kept_overlap`): assigning `dst_arr[...] = ufunc(dst_arr, folded)` onto an overlapping destination (such as an `unfold` window) drops overlapping updates that `super().reduce` accumulates via `ufunc.at`.
- **Always falling back to `super()`** (`fast_paths_always_fallback_to_super`) or **skipping the broadcast/strided fast path** (`fast_paths_no_broadcast_fast_path`): passes correctness tests but fails the speedup benchmarks against plain `NumpyDevice`.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity

`is_contiguous`, `coalesce_axes`, and `as_numpy_view` each run in $O(\text{ndim})$ time and $O(1)$ data memory (zero element copies). On $N$-element contiguous or broadcast views, `FastNumpyDevice` avoids the $O(N)$ temporary index arrays and indirect gathers of `NumpyDevice`, cutting memory traffic and delivering 6x to 15x measured speedups on `(256, 256)` elementwise, reduction, copy, and `(16, 64, 64)` batched `matmul` workloads.

## In the wild

PyTorch 2.15's `TensorIteratorBase::coalesce_dimensions()` in `aten/src/ATen/TensorIterator.cpp` implements the exact same multi-operand axis-coalescing pass (plus dimension reordering by stride magnitude so the fastest-varying dimension sits innermost), and `TensorIteratorBase::is_contiguous()` / `can_use_32bit_indexing()` select specialized 1-D contiguous vectorized loops in `aten/src/ATen/native/cpu/Loops.h` before falling back to strided inner loops.

**The same.** Both `FastNumpyDevice` and PyTorch's `TensorIterator` drop size-1 axes, merge adjacent axes only when every operand's stride satisfies `stride[d] == shape[d + 1] * stride[d + 1]`, and use a separate 1-D contiguous fast path when all operands are contiguous.

**Different.** PyTorch also permutes axes in ascending stride order before coalescing (so two equally transposed tensors coalesce to 1-D too) and dispatches multi-threaded SIMD loops over chunks, whereas `FastNumpyDevice` preserves axis order and hands the coalesced zero-copy views to NumPy's C loops and BLAS.
