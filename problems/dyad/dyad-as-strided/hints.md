This lesson has no new machinery. `as_strided` is the `_make_view` of lesson 2 with one check in front of it, and the check is the address formula of lesson 1 evaluated at one index. Which index of a view has the largest position when no stride is negative? Lesson 4's odometer ends on it.

---

For `unfold`, do what the statement does for the diagonal, and what lesson 2 did for a slice: write the address of one element of the result with the formula of lesson 1, then sort the terms by the index they multiply. The statement says which element of `self` the element `[..., w, ..., j]` is. Whatever multiplies `w` is the stride of the window axis, whatever multiplies `j` is the stride of the new last axis, and what multiplies neither belongs to the offset.

---

Your own tools settle every doubt here. Build `x = dd.arange(12)` or the `x` of the statement, where each element equals its storage position, so that `print(v)` shows which cells a view reads. `v.stride()` and `v.storage_offset()` show the record. Write down the windows or the diagonal you expect by hand before you print.

---

When a gauntlet case fails, the message names the whole chain, and the last operation in it is the one whose result differs. Every operation before it already matched PyTorch. Rebuild the chain in the scratchpad up to the step before, print that tensor's record, and apply the last operation by hand on paper. If the last operation belongs to an earlier lesson, its statement has the rule that the message quotes.
