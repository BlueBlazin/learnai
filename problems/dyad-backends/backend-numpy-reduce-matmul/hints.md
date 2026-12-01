In `reduce(self, op, dst, src)`, remember that `dyad`'s front end has already initialized `dst.buffer` with the reduction identity and given `dst` stride 0 along every reduced axis. Return immediately if any dimension of `src` has size 0 so empty reductions keep their identity values untouched.

---

For non-empty `reduce`, gather all source elements through `_view_positions(src)` before modifying `dst.buffer` (which also keeps same-buffer overlap safe), and compute the destination index array with `_view_positions(dst)`. Avoid buffered fancy-indexed assignment, which loses duplicate-index updates; instead look up the NumPy ufunc in `_REDUCE_UFUNCS` and call its `.at` method with warnings suppressed via `np.errstate`.

---

In `matmul(self, dst, a, b)`, read the batch size and matrix dimensions `(B, n, m)` from `a.shape` and the trailing width `p` from `b.shape`. Handle the two zero-size cases before gathering: if `B`, `n`, or `p` is `0`, return immediately; if `m` is `0`, zero-fill every cell of `dst` (for instance via `self.fill`) and return.

---

For non-empty `matmul`, gather both operands through `_view_positions` and reshape them in row-major order to `(B, n, m)` and `(B, m, p)`, run `np.matmul` directly on their native dtype with warnings suppressed via `np.errstate`, and scatter the flattened result into `dst.buffer` at `_view_positions(dst)` so non-contiguous and offset destinations are written accurately.
