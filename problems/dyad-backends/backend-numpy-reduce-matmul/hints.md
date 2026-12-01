In `reduce(self, op, dst, src)`, remember that `dyad`'s front end has already initialized `dst.buffer` with the reduction identity and given `dst` stride 0 along every reduced axis. If `0 in src.shape`, return immediately so empty reductions keep their identity values untouched.

---

For non-empty `reduce`, gather `vals = src.buffer[_view_positions(src)]` and `dst_pos = _view_positions(dst)`. Do not write `dst.buffer[dst_pos] = ufunc(dst.buffer[dst_pos], vals)`: NumPy's fancy-indexed assignment buffers the read and loses duplicate-index updates. Look up `ufunc = _REDUCE_UFUNCS[op]` and call `ufunc.at(dst.buffer, dst_pos, vals)` inside `np.errstate(all="ignore")` for unbuffered in-place accumulation.

---

In `matmul(self, dst, a, b)`, unpack `batches, n, m = a.shape` and `p = b.shape[2]`. Handle the two zero-size cases before gathering: if `batches == 0 or n == 0 or p == 0`, return immediately; if `m == 0`, call `self.fill(dst, 0)` and return so every cell of `dst` gets the empty dot product `0`.

---

For non-empty `matmul`, gather both operands through `_view_positions` and reshape them in row-major order to `(batches, n, m)` and `(batches, m, p)`, run `np.matmul(a_mat, b_mat)` inside `np.errstate(all="ignore")`, and scatter `out.ravel()` into `dst.buffer[_view_positions(dst)]` so non-contiguous and offset destinations are written accurately.
