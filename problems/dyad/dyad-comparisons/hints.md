Look at your `_binary_op` and find every place where a dtype is used. There should be two kinds of use: casting the operands, and allocating the result. If one variable serves both, this lesson is the reason to split it.

---

Fill in the table of the statement for `dd.tensor([2, 0, 1]) == dd.tensor([True, True, True])` by hand, once with the comparison's row and once with the logical row. The two rows differ in one cell, and that cell is the whole change to the function.

---

`logical_not` has one operand, so it does not go through `_binary_op`. The unary front end allocates its result with the dtype of the tensor it is given. What do you have to give it so that the result is bool?

---

`_mask_op` adds no computation. It chooses a kernel operation and forwards to a front end you already have. The choice needs one fact, the dtype the operation would compute in, and a function from the dtypes lesson answers that for tensors and Python numbers alike. Remember that `~x` arrives with `x` in both positions, so only one operand may be counted, and that the unary and the binary front ends take different numbers of operands.
