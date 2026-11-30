Start with one axis. A 1-d tensor of `n` elements covers `n` cells in a row exactly when its stride is 1, and for `n = 1` the stride does not matter. Now take two axes and ask which of them must have the stride 1, and what the other stride has to be for the rows of cells to follow each other without a gap and without sharing a cell.

---

The dense test never needs the offset, and it never needs to know which axis comes first in the shape. `x` and `x.mT` cover the same twelve cells, and the test must give both the same answer. Pair each size with its stride and put the pairs in an order in which "the next stride is the previous stride times the previous size" can be checked from the smallest stride up.

---

For the internal check, do not try to find out whether two elements share a cell. PyTorch asks a narrower question that one pass over the shape and the strides answers: is there an axis along which moving changes the index and not the cell? The overlapping windows of `unfold` have no such axis, and they pass.

---

For the partial check, write the three steps of the statement as three early exits, in that order, before any arithmetic. What is left is two dense tensors over one storage. A dense tensor is fully described by two numbers, where its block starts and where it ends, so the last step is a comparison of two ranges. Treat "the same range" first, because it is the one case in which sharing every cell can be harmless, and there the strides decide.

---

Two half-open ranges `[a, b)` and `[c, d)` share a cell exactly when `a < d and c < b`. With `<=` two blocks that only touch, like `v[:3]` and `v[3:]`, would be refused.
