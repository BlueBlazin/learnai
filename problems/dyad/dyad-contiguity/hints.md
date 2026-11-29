Take the contiguous `(2, 3, 4)` tensor with strides `(12, 4, 1)` and write down its row-major positions from index `(0, 2, 3)` to index `(1, 0, 0)`. The position moves from 11 to 12, one cell, while two indices fall back to 0 and one goes up. Which changes to the position, one per advance and one per reset, add up to that `+1`?

---

For `is_contiguous`, ask what the stride of an axis has to be so that one step along it lands exactly behind the block of elements that the axes to its right cover. Then ask which strides are never multiplied by anything but 0 in the address formula. Those cannot make a tensor fail the test.

---

The odometer keeps one invariant: after every move, the running position equals the address formula applied to the current indices. Advancing an axis adds its stride. An axis that reaches its size has had its stride added `size` times since it was last at 0, so going back to 0 subtracts exactly that, and nothing about any other axis. Check a carry by evaluating the formula at the index you land on.

---

`copy` does not need to know anything about shapes beyond what `strided_positions` already handles. The `k`-th element of `dst` and the `k`-th element of `src` are the same index, because both walks are in row-major order over one shape. So the kernel is two walks side by side, one read and one write per step. `fill` is one walk.

---

`clone` is three things in order: a new tensor of the same shape and dtype on the same device, which is contiguous because every factory result is; the `View` of each tensor; one call of the device's `copy`. For `arange`, count the elements first, with a ceiling and not a floor: `arange(0, 5, 2)` has the elements 0, 2, 4, and $5 / 2 = 2.5$. Count with that one division. A loop that adds `step` until it passes `end` collects a rounding error with every addition and ends one element early or late.
