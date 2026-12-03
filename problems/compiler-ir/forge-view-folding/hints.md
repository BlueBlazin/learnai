For `is_contiguous()`, return `True` when `self.numel == 0`. Otherwise scan `zip(reversed(self.shape), reversed(self.strides))` with `expected = 1`, skipping axes with `size == 1`, returning `False` if `stride != expected`, and updating `expected *= size`. For `coalesce_axes()`, drop size-1 axes and merge adjacent `(prev_sz, prev_st)` and `(size, stride)` whenever `prev_st == size * stride` into `(prev_sz * size, stride)`.

---

For `compose_slice(starts, stops, steps)`, normalize each axis with `s, e, stp = slice(st, sp, step).indices(size)` after checking `step > 0`. Update `offset += s * stride`, append `max(0, (e - s + stp - 1) // stp)` to `new_shape`, and append `stride * stp` to `new_strides`. For `compose_expand(target_shape)`, prepended axes get stride `0`, aligned axes with `td in (-1, sd)` keep `(sd, st)`, and aligned size-1 axes get `(td, 0)`.

---

For `try_compose_reshape(target_shape)`, resolve `-1`, handle `numel == 0`, `new_shape == ()`, and `numel == 1`, then coalesce `self` into chunks `[(c_sz, c_st), ...]`. Walk the non-1 dims of `new_shape`: each dim must divide the current chunk's remaining size `c_rem` (else return `None`). Collect indices in `group` until `c_rem == 1`, then fill `new_strides` for `reversed(group)` starting from `c_stride` (`st *= new_shape[idx]`) and advance to the next chunk. Finally fill size-1 axes right-to-left with the trailing stride product.

---

In `fold_views(graph)`, call `infer_types(graph.clone())` and walk `src.topo_sort()`, tracking `remap`, `views`, and `roots`. Elide `contiguous` only when `in_view.is_contiguous() and in_view.offset == 0`. For `reshape`, call `in_view.try_compose_reshape(...)`; when it returns `None`, emit a new `contiguous` node (`source_view=in_view`, `source_root=in_root`, fresh `view_root=copy_name`) and attach the `reshape` to that copy node. Record `attrs["view"]` and `attrs["view_root"]` on every node and remap `out.outputs`.
