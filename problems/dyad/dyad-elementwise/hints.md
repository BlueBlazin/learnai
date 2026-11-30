Start with the kernel, and with the copy kernel of the contiguity lesson open beside it. That kernel already walks two views of one shape side by side. What changes when there is a third view, and when a function is applied to what was read before it is written?

---

A kernel must not look at shapes to decide anything. If you find yourself testing for a stride of 0 or for "is this operand a scalar" inside `binary`, the work belongs to the front end, which has already turned every operand into a record of the result's shape. Three calls of `strided_positions`, one per record, stepped together.

---

In `_binary_op`, settle two things before you cast anything: the dtype the operation computes in, and the name of the kernel operation. They start as `result_type(a, b)` and `op`. Each rule of the statement (true division, bools) changes one of the two, or raises. In this lesson the result is allocated with the computing dtype. The next lesson gives some results a dtype of their own, in the two lines you leave as `raise NotImplementedError`.

---

After the dtypes are known, the order is fixed by what each step needs. The device comes from the tensor operands, and a Python number needs that device to become a tensor. Every operand is then a tensor of the computing dtype, so `broadcast_tensors` applies. Its result gives the shape to allocate. The last line before `return` is the kernel call with three `_operand()` records, the result first.

---

Check your reflected methods on an operation that is not symmetric. `2 - i` for `i = dd.tensor([7, -7, 2])` is `[-5, 9, 0]`. The method Python calls for it is `i.__rsub__(2)`: `self` is the right operand.
