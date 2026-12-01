Start with the three helper functions before touching `FastNumpyDevice`. In `is_contiguous(view)`, treat any empty view (a shape containing `0`) immediately as `True`, then iterate `(size, stride)` pairs in reverse while tracking the running element-count product from `1`: skip any axis with size `1` (including trailing ones), verify the stride equals the running product, and multiply the product by that axis size.

---

In `coalesce_axes(views)`, first return the views unchanged as a tuple if any dimension has size `0` (before removing size-1 axes). Next drop every axis with size `1` (returning 0-D views if nothing remains). Then scan adjacent axes from right to left and merge an outer and inner axis only when the outer stride equals the inner size times the inner stride in *every* view, multiplying the outer size by the inner size and keeping the inner stride for each view.

---

In `as_numpy_view(view)`, remember that `dyad` stores strides in *elements* while `np.lib.stride_tricks.as_strided` expects strides in *bytes*. Slice the buffer starting at `view.offset` so the base pointer sits at the right element, multiply every stride by the buffer dtype's item size (`itemsize`), and return a fresh empty NumPy array of matching shape and dtype when any axis has size `0`.

---

In `FastNumpyDevice`, check the contiguous 1-D slice path first (always slicing from each operand's own `offset`, including `dst.offset`!) for `fill`, `copy`, `unary`, `binary`, and `where`. When not all operands are contiguous, coalesce all operand views together, check `_is_non_overlapping_view` on the coalesced destination (falling back to `super()` if it overlaps), and operate directly through `as_numpy_view`. In `reduce`, separate coalesced axes into reduced axes (destination stride 0 with size greater than 1) and kept axes, verify the kept destination axes do not overlap, fold with the ufunc's `.reduce` method, and combine the folded result with the existing destination values so initial values in `dst.buffer` are never discarded.
