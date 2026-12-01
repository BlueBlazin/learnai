This is the culminating milestone of `dyad-backends` and the "From Scratch" course, so these hints provide diagnostic invariants and pointers to earlier lessons rather than shader code or formulas.

Start by testing `take`, `put`, and `put_add` directly through `dev.take`, `dev.put`, and `dev.put_add` before running any `dyad` indexing or `nabla` training. Remember from `backend-webgpu-binary` how `_dispatch` orders `@group(0)` bindings (`[*read_buffers, write_buffer, meta_buf]`) and how `_pack_strided_meta` orders offsets and stride arrays: check that every shader's `@binding(k)` indices and `struct Meta` fields match the exact argument tuples you pass to `_pack_strided_meta` and `_dispatch`, and verify that `0 in shape` returns with zero dispatches.

---

Isolate `put_add` under heavy thread contention in the scratchpad using a small destination (for example 1 or 4 slots) and at least 512 or 2,048 colliding writes:
- On `float32`, check that summing `N` copies of an exact power of two such as `0.25` into 1 slot produces the exact sum `N * 0.25`; any shortfall points to a non-atomic read-modify-write race.
- On `int64`, verify that `N` colliding increments produce the exact total.
- On `bool`, verify that colliding `False` writes never overwrite a `True` written by another thread (`put_add` on `bool` is logical OR, as tested in `backend-numpy-positions`).

---

Next, test `dyad`'s higher-level indexing operations (`index_select`, `gather`, `scatter_`, `scatter_add_`, `index_put_`, `index_add_`, boolean masks, and `nonzero`) on `"webgpu"` against `"numpy"` on strided and offset views:
- If `take` or `put` fails only on sliced views, check that `M.dst_off`, `M.pos_off`, and `M.src_off` are all applied in the odometer loop.
- Check `dev.readbacks` around `table[tok]`: you should see exactly `2` readbacks from `dyad`'s index bounds check and positive `dev.dispatches`. If `dev.readbacks` is unexpectedly huge or `dev.dispatches` is zero, a kernel may be falling back to host reads or writes.

---

Finally, diagnose `train_rnn_on_device` by comparing a short 5-step run on `device="webgpu"` side by side against `device="numpy"` with the same `seed`:
1. Confirm every tensor in `model.parameters()` has `p.device is dd.device(device)` and `p.dtype is dd.float32`, and that `len(losses) == steps`.
2. If step 0 loss differs between `"webgpu"` and `"numpy"`, check the RNG seed order, token/target slicing (`sequence[:-1]` vs `sequence[1:]`), or a forward kernel (`take`, `matmul`, `reduce`, `unary`).
3. If step 0 matches closely but step 1 diverges, inspect `model.embed.weight.grad` right after `loss.backward()`: embedding backward is the primary consumer of `put_add`, so a divergence after step 0 almost always points to a race or offset bug in `put_add`.
