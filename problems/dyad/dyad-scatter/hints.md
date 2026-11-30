Start with `_scatter` and compare it side by side with `gather`. In `gather`, `_positions_along(self, dim, index, "index")` gives the storage positions to read from `self`. In `_scatter`, the exact same call gives the storage positions to write into `t`. What is the only extra step needed on `src` before passing `positions` and `src` to `put` or `put_add`?

---

The key ordering invariant in `_scatter` is that no storage cell and no `_version` may change if any argument, dtype, device, or overlap check fails, and those checks still apply when `index` has no elements. Separate the checks that always apply (argument types, scalar range or `src` dtype, devices, `dim`, and both overlap checks) from the work that only makes sense when `index` is non-empty (normalizing 0-d shapes, validating scatter shapes, computing positions, slicing the corner of `src`, and calling the kernel). Increment `_version` only at the end.

---

In `index_add_`, let the given `_check_index_add(self, dim, index, source)` do the argument and shape checks first, then check devices and both overlap conditions. To turn the 1-D `index` into a full-rank index tensor for `_positions_along`, give it shape `[1, ..., len(index), ..., 1]` with `index.numel()` at position `dim`, then `.expand(source.shape)`. Remember to handle 0-d `self` and `source` as shape `(1,)`.

---

PyTorch's out-of-range error for `index_add_` depends only on `target.ndim` and `dim`: pass `RuntimeError` to `_positions_along` when `target.ndim > 1 and dim in (0, target.ndim - 1)`, and `IndexError` otherwise. Since `_positions_along` already calls `_checked_index` with that error class and `wrap=False`, negative and too-large entries raise the exact exception PyTorch raises.
