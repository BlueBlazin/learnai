Take the contiguous `(2, 3, 4)` record with strides `(12, 4, 1)` and write down its row-major positions from index `(0, 2, 3)` to index `(1, 0, 0)`. The position moves from 11 to 12, one cell, while two indices fall back to 0 and one goes up. Which changes to the position, one per advance and one per reset, add up to that `+1`?

---

The odometer keeps one invariant: after every move, the running position equals the address formula applied to the current indices. Advancing an axis adds its stride. An axis that reaches its size has had its stride added `size` times since it was last at 0, so going back to 0 subtracts exactly that, and nothing about any other axis. Check a carry by evaluating the formula at the index you land on.

---

Decide what happens before the first move. The walk as described visits the offset first and looks at sizes afterwards. Which records have no element at the offset, and which have exactly one element and no axis to advance?

---

`fill` needs nothing about shapes beyond what `strided_positions` already handles: it is one walk over `dst` with one write per position. Convert the value once, before the loop, with the cast that belongs to the buffer's typecode.
