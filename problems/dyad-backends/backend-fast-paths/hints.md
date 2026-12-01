Start with the three helper functions before touching `FastNumpyDevice`. In `is_contiguous(view)`, handle `0 in shape` immediately as `True`, then iterate `(size, stride)` in reverse, skipping any axis with `size == 1`, checking `stride == expected`, and multiplying `expected` by `size`.

---

In `coalesce_axes(views)`, first return `tuple(views)` untouched if `0 in shape`. Next filter out every axis with `size == 1` (returning 0-D views `shape=(), strides=()` if nothing remains). Then scan adjacent axes `(d, d + 1)` from right to left and merge them only when `st[d] == shape[d + 1] * st[d + 1]` holds for *every* view in `views`, updating `shape[d]` to `shape[d] * shape[d + 1]` and each view's stride `d` to `st[d + 1]`.

---

In `as_numpy_view(view)`, remember that `dyad` stores strides in *elements* while `np.lib.stride_tricks.as_strided` expects strides in *bytes*. Slice `buffer[offset:]` so the base pointer starts at `offset`, multiply every stride by `buffer.dtype.itemsize`, and return `np.empty(shape, dtype=buffer.dtype)` when `0 in shape`.

---

In `FastNumpyDevice`, check contiguous 1-D slices `buf[offset : offset + n]` first (remembering `offset` on every operand!) for `fill`, `copy`, `unary`, `binary`, and `where`. When not all contiguous, coalesce all operand views together, check `_is_non_overlapping_view` on the destination (falling back to `super()` if it overlaps), and operate directly on `as_numpy_view(...)`. In `reduce`, split coalesced axes into reduced (`dst_c.strides[d] == 0 and dst_c.shape[d] > 1`) and kept axes, verify kept axes are non-overlapping, fold with `ufunc.reduce`, and combine into `dst_arr` with `ufunc(dst_arr, folded)` so initial values in `dst.buffer` are never discarded.
