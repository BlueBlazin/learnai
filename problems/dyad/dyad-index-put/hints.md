Work on paper first: `x = dd.zeros(3)`, positions `[0, 0, 2]`, values `[1.0, 2.0, 3.0]`. Write the three (position, value) pairs in the order a kernel meets them. Run a loop of plain assignments over them by hand, then a loop of `+=`. Those two loops are the two kernels, and the cell that differs between the results is the lesson.

---

No write in this lesson needs new arithmetic for its positions. Each one visits the cells that some read of the last two lessons visits, and that read already calls a function that returns those cells as an int64 tensor. Match the four writes to their reads before you write a line.

---

A kernel pairs element `i` of `positions` with element `i` of `src`, so both must have one shape when you call it. The values arrive in three forms: a number, a tensor smaller than the positions that broadcasts to them, and for the scatters a tensor larger than the index of which a corner is used. Each can be brought to the shape of the positions as a view. A number is a tensor of one element first.

---

`index_add_` has an index with one axis and a `source` with several, while `_positions_along` wants an index with one element for every value that is written. Give the index the shape of `source`: lay it along `dim` with size 1 on every other axis, then stretch it. After that the method differs from a `scatter_add_` only in its checks.

---

Order every function the same way: all the checks, then the one kernel call, then the version. When a test reports that a refused call changed the storage or the version, something that can raise runs after the kernel. The overlap check asks whether two elements of the tensor you write to share a cell, which a stretched axis causes. It needs nothing but the shape and the strides.
