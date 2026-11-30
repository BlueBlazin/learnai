Draw the storage of `x = dd.arange(12).view(3, 4)` as twelve cells in a row and mark the cells of `x.mT`, of `x[:, 1:3]`, and of `x[0].expand(2, 4)`, as in Figure 1. One drawing is a block, one has gaps, and one uses cells twice. Then read the strides of each: which axis moves by one cell, and how far does the other axis jump compared with the run of cells the first one covers?

---

`x` and `x.mT` cover the same twelve cells, so the dense test must give both the same answer. Nothing in it may depend on where an axis stands in the shape, and nothing on the offset. A function that walks the axes from the right is testing contiguity, which `x.mT` fails.

---

For the internal check, do not try to find out whether two elements share a cell. PyTorch asks a narrower question that one pass over the shape and the strides answers: is there an axis along which moving changes the index and not the cell? The overlapping windows of `unfold` have no such axis, and they pass.

---

For the partial check, first set aside every pair for which the question is not asked. What is left is two blocks over one storage, and a block is two numbers: where it starts and where it ends. Draw two ranges on a line in the ways they can lie: apart, touching, crossing, and one on top of the other. The last is the one case in which sharing every cell can be harmless, so treat it first, and there the strides decide.

---

Two half-open ranges `[a, b)` and `[c, d)` share a cell exactly when `a < d and c < b`. With `<=` two blocks that only touch, like `v[:3]` and `v[3:]`, would be refused.
