Describe each axis of `x` as a pair: its size and its stride. Which pairs does `x.permute(2, 0, 1)` have, and in which order? Does any pair change?

---

For the strides of the worked example, use the element you know. `p[3, 1, 2]` must be at position 23, where `x[1, 2, 3]` is. In `x` the index 3 was multiplied by 1, the index 1 by 12, and the index 2 by 4. In `p` the same three products must appear, with the indices now in the order `(3, 1, 2)`.

---

To check which way a permutation goes, read `dims` as a list of sources: position `k` of the result is filled from axis `dims[k]` of the input. Building the result by assigning to position `dims[k]` is the inverse permutation. A test with `transpose` cannot tell the two apart. `permute(2, 0, 1)` on a tensor with three different sizes can.

---

`squeeze` keeps a list of (size, stride) pairs and drops some of them. An axis is dropped only when two things are true at once: it was asked for (always, for `squeeze()`), and its size is 1.

---

For `unsqueeze`, wrap `dim` against `ndim + 1`, the number of axes of the result, not against `ndim`. Then the new axis goes in front of the axis that currently has that number, and its stride is that axis's size times that axis's stride. When `dim` equals `ndim` there is no such axis, and the stride is 1.
