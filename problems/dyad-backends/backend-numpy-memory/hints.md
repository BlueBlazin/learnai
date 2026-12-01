Start with the five memory methods: each buffer is a 1-D `np.ndarray` created with `_NP_DTYPE[dtype]`. Pay attention to the boundary between NumPy and Python: indexing a NumPy array (`buffer[position]`) or calling `list(buffer)` produces NumPy scalar objects (`np.float32`, `np.int64`, `np.bool_`) instead of native Python `float`, `int`, and `bool` values. Check which NumPy methods convert scalars and arrays back to pure Python types.

---

For `upload` and `write`, cast values through `dtype.python_type` before storing into the NumPy buffer so floats truncate toward zero for `int64` and `NaN` converts to `True` for `bool`. Wrapping float32 stores in `np.errstate(over="ignore")` prevents spurious runtime warnings when a large finite float rounds to `inf`.

---

To vectorize `_view_positions(view)` without looping over elements, start from a 1-element `np.intp` array holding `[offset]`, then loop over `(size, stride)` pairs in forward axis order. At each axis, compute the 1-D vector of offsets `0, stride, ..., (size - 1) * stride`, broadcast-add it onto every position accumulated so far as a 2-D outer sum (previous positions as rows, axis offsets as columns so the last axis varies fastest), and flatten the result to 1-D.

---

Handle `0 in shape` up front in `_view_positions`, `fill`, and `copy` so empty views return immediately and never touch storage. In `copy(dst, src)`, materialize the gathered source values first, cast them to `dst.buffer.dtype` (suppressing NumPy numeric warnings with `np.errstate(all="ignore")`), and only then assign into `dst.buffer[_view_positions(dst)]` so same-buffer overlapping views cannot clobber unread cells.
