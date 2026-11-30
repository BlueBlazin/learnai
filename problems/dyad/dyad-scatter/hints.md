Start with `_scatter` and compare it side by side with `gather`. In `gather`, `_positions_along(self, dim, index, "index")` gives the storage positions to read from `self`. In `_scatter`, the exact same call gives the storage positions to write into `t`. What is the only extra step needed on `src` before passing `positions` and `src` to `put` or `put_add`?

---

For `_scatter`, order all checks before writing and before incrementing `_version`: check `index` is a tensor, validate `src` (tensor for `"put_add"`, tensor or `_check_number` for `"put"`), compare devices, normalize `dim`, check `src.dtype is t.dtype`, and run both `_check_no_internal_overlap(t)` and `_check_no_overlap(t, *inputs)`. Only if `index.numel() > 0` do you normalize 0-d `index`, expand a scalar `src` to `index.shape`, call `_check_scatter_shapes`, compute `_positions_along`, slice `src` to the corner `src[:n0, ..., :nk]`, and invoke `kernel`.

---

In `index_add_`, let the given `_check_index_add(self, dim, index, source)` do the argument and shape checks first, then check devices and both overlap conditions. To turn the 1-D `index` into a full-rank index tensor for `_positions_along`, give it shape `[1, ..., len(index), ..., 1]` with `index.numel()` at position `dim`, then `.expand(source.shape)`. Remember to handle 0-d `self` and `source` as shape `(1,)`.

---

PyTorch's out-of-range error for `index_add_` depends only on `target.ndim` and `dim`: pass `RuntimeError` to `_positions_along` when `target.ndim > 1 and dim in (0, target.ndim - 1)`, and `IndexError` otherwise. Since `_positions_along` already calls `_checked_index` with that error class and `wrap=False`, negative and too-large entries raise the exact exception PyTorch raises.
