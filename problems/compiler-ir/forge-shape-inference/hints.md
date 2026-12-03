Start with the four pure shape/dtype helpers (`promote_dtype`, `broadcast_shapes`, `infer_matmul_shape`, `infer_reduce_shape`). For `broadcast_shapes`, pad the shorter tuple on the LEFT with `1`s so dimensions align from the right, matching PyTorch and NumPy.

---

In `infer_matmul_shape`, handle the four rank combinations cleanly: reject any 0-D operand; handle `1-D @ 1-D -> ()`, `1-D @ N-D -> (*b[:-2], b[-1])`, and `N-D @ 1-D -> a[:-1]` explicitly; and for `N-D @ M-D`, verify `a[-1] == b[-2]` and broadcast `a[:-2]` with `b[:-2]` via `broadcast_shapes`.

---

In `infer_view_type`, preserve exact non-contiguous strides on views instead of calling `TensorType.contiguous`:
- `permute`: reorder both `shape` and `strides` by normalized `dims` (after verifying `sorted(dims) == list(range(ndim))`).
- `slice`: check `step > 0`, normalize `(s, e, stp) = slice(st, sp, step).indices(dim_sz)`, compute length `max(0, (e - s + stp - 1) // stp)`, and multiply `stride * stp`.
- `expand`: prepended axes get stride `0` (and cannot be `-1`); aligned axes keep `(src_d, src_st)` if `target == -1` or `target == src_d`, set `(target, 0)` if `src_d == 1`, and raise `ShapeError` otherwise.

---

In `infer_types`, call `graph.validate()` and iterate `graph.topo_sort()`. Check `input` nodes have `node.type is not None` (raising `ShapeError` otherwise), fill `const` nodes if `node.type is None`, require `cond.dtype == "bool"` for `where`, promote `sum` on `"bool"` to `"int64"`, and use `"float32"` for `div`, `matmul`, and transcendental unary ops.
