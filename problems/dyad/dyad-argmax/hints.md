The `reduce` kernel can only fold values. So ask what tensor of values has, as its minimum along `dim`, the index you want. You already have every operation needed to build it: a reduction that keeps the axis, a comparison, `arange`, `view`, and `where`.

---

`arange(n)` has one axis. To stand for "the index along axis `dim`" of a tensor with several axes, it needs a shape that broadcasts against that tensor: `n` on axis `dim` and 1 on the others. Then the element at index `(i, j, k)` of the broadcast is `j` when `dim` is 1, whatever `i` and `k` are.

---

Where an element is not the extreme of its slice, the tensor you reduce must hold something that can never be the minimum. Pick it from what you know about the indices: they run from 0 to `n - 1`. Then test your function on a slice that holds a nan, and compare with the `[!CHECK]` of the statement: a nan has to be marked as a hit by a second test, and a given method is that test.

---

Without `dim`, the answer is the index along the only axis of a 1-D tensor that has the same elements in row-major order. You wrote the operation that gives that tensor for any layout, copying only when it must. Do not lay a 1-D record over the storage yourself: that counts cells, and a transposed tensor has its elements in another order.

---

`max` first tells its three calls apart, by which arguments were passed and not by their values: that is what `_NO_DIM` is for, since `None` and `False` are things a caller can pass. After that `max(dim)` is two calls and a constructor. Check three things once the values are right: both tensors get the same `keepdim`, `min` asks for the indices of the smallest, and the bool refusal sits in `argmax` and `argmin` only. For `keepdim=True` without `dim` in `argmax`, the result must own its storage, so a view of the 0-d result will not do.
