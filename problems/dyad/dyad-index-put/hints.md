Work on paper first: `x = dd.zeros(3)`, positions `[0, 0, 2]`, values `[1.0, 2.0, 3.0]`. Write the three (position, value) pairs. Run a loop of plain assignments over them by hand, then a loop of `+=`, then both loops again with the pairs in reverse order. Those two loops are the two kernels. One of them gives the same buffer in both orders, and the cell that differs in the other is the lesson.

---

No write in this lesson needs new arithmetic for its positions. `x[index] = value` visits the cells that `x[index]` reads, and that read already calls two functions that return those cells as an int64 tensor. Find them in `_getitem_tensors` before you write a line.

---

A kernel pairs element `i` of `positions` with element `i` of `src`, so both must have one shape when you call it. The values arrive as a number, as a tensor of the shape of the positions, or as a smaller tensor that broadcasts to it. Each can be brought to that shape as a view, without copying a value. A number is a tensor of one element first.

---

There are three ways in: assignment, `index_put_` without the flag, and `index_put_` with it. Ask what differs between them. Assignment prepares its value in two ways that `index_put_` does not, and the flag changes one name. Everything else is one function, and the statement gives it a signature.

---

Order that function the same way every in-place operation is ordered: all the checks, then the one kernel call, then the version. When a test reports that a refused call changed the storage or the version, something that can raise runs after one of the other two. The overlap check is given: your part is to hand it the value as the caller passed it, and the index tensors that could be views of `t`.
