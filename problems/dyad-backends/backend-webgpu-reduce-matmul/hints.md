Think about which loop runs across GPU threads and which loop runs inside a single thread. In `reduce`, each GPU thread should correspond to one unique output cell (`out_size` threads total) rather than one input element. Splitting axes into `kept` (where `not (s == 0 and n > 1)`) and `red` (where `s == 0 and n > 1`) gives two small coordinate spaces: an outer space decoded from the thread index `i`, and an inner space iterated serially by `r` from `0` to `red_size - 1`.

---

Check the two edge cases of the axis partition in `reduce`:
- When `kept` is empty (such as reducing an entire tensor to a scalar, or a 0-D tensor), `out_size` must still be `1` and `kept_ndim` is `0`, so the outer right-to-left loop runs zero times and leaves `pd = M.dst_off` and `ps_base = M.src_off`.
- When `red` is empty (such as a 0-D reduction or reducing an axis of size 1), `red_size` must still be `1` and `red_ndim` is `0`, so the inner `r` loop runs once at `ps = ps_base` and folds that single element into `O[pd]`.
- Always initialize `acc = O[pd]` before the `r` loop, and use `fmax_nan` / `fmin_nan` from `_WGSL_HELPERS` for `float32` `maximum` and `minimum`.

---

For `matmul`, avoid `_pack_strided_meta`: all three operands are guaranteed 3-D `(B, n, m)`, `(B, m, p)`, `(B, n, p)`, so a flat 17-word `<17I` struct (`batches, n, m, p, total, dst_off, a_off, b_off, dst_s0..s2, a_s0..s2, b_s0..s2`) is simpler and needs no loops over `ndim`. Decode `idx` in row-major order over `(batches, n, p)` (`j = idx % p`, `row = (idx / p) % n`, `batch = idx / (n * p)`), and use the exact per-axis strides (`a_s0, a_s1, a_s2` and `b_s0, b_s1, b_s2`) so transposed and broadcast-batch views (stride `0` on axis `0`) work automatically.

---

Double-check empty and aliased cases before submitting:
- In `reduce`, return early if `0 in src.shape`, raise `ValueError` if `len(src.shape) > _MAX_DIMS` or `op` is unknown, and pass `(src.buffer,)` to `_dispatch` so same-buffer `dst.buffer is src.buffer` gets a GPU snapshot automatically.
- In `matmul`, return early only when `total = batches * n * p == 0`, NOT when `m == 0`: when `m == 0` and `total > 0`, launching `total` threads with `acc` initialized to `0.0` (or `0`) runs zero `k` iterations and writes `0` into every cell of `dst`. Pass `(a.buffer, b.buffer)` to `_dispatch` so aliased `dst` is also snapshotted on the GPU.
