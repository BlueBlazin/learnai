Work on paper first, for `x` of shape `(3, 4)` with strides `(4, 1)` and `x.gather(1, dd.tensor([[2], [0], [3]]))`. Write the storage position of each of the three elements read. Then write the same three numbers as the sum of two small tensors: one that depends only on the index, and one that depends only on the row.

---

Compare with the positions of Indexing with Tensors. There the index tensors had to be broadcast and placed among the axes of the result. Here the index already has the shape of the result, with one axis for each axis of `x`, so its term needs no reshaping. What is left to decide is the size of the term of every other axis. Ask which tensor's rows the result has: those of `x`, or those of `index`.

---

Refuse before you compute. Three questions, in this order: does `index` have as many axes as `t`, is it no larger than `t` on every axis but `dim`, and are its elements in range. The third is `_checked_index` with the exception class the caller passed and without wrapping. Decide before the three what a 0-d tensor is to them: one axis of one element. If the second is skipped, a coordinate on another axis runs past the end of `t`, and the position it gives can still lie inside the storage.

---

For `index_select` you already have an operation that picks whole slices of one axis with an index tensor: indexing with a tensor and `:` on the axes before it. Two things differ, the handling of a negative index and the exception types. Settle both on the index before you hand it over. Which exception an element out of range gets depends on `self` and `dim` alone, so it can be decided before the index is read.
