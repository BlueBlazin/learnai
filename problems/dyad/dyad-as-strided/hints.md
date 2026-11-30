This lesson has no new machinery. `as_strided` is your `_make_view` with one check in front of it, and the check is the address formula evaluated at one index. Which index of a view has the largest position when no stride is negative? The odometer of `strided_positions` ends on it.

---

For `unfold`, do what the statement does for the diagonal, and what the lesson on indexing did for a slice: write the address of one element of the result with the address formula, then sort the terms by the index they multiply. The statement says which element of `self` the element `[..., w, ..., j]` is. Whatever multiplies `w` is the stride of the window axis, whatever multiplies `j` is the stride of the new last axis, and what multiplies neither belongs to the offset.

---

Your own tools settle every doubt here. Build `x = dd.arange(12)` or the `x` of the statement, where each element equals its storage position, so that `print(v)` shows which cells a view reads. `v.stride()` and `v.storage_offset()` show the record. Write down the windows or the diagonal you expect by hand before you print.

---

When a gauntlet case fails, the name in the message is a chain of operations, and the last one is the first whose result differs from PyTorch's. Every operation before it matched, and operations that both libraries refused are left out of the name. The detail shows your record and PyTorch's for the result, then the record of the tensor that last operation was applied to, with the number of cells in its storage, and a line that builds that tensor: `dd.arange(cells).as_strided(shape, strides, offset)`. Run that line in the scratchpad, apply the one operation, and compare `stride()` and `storage_offset()` with the two records. The sentence at the end of the message is the rule of that operation. If the operation belongs to an earlier lesson, that lesson's statement derives the rule.
