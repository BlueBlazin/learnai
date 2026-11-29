Start with two axes. A tensor has shape `(3, 2)` and strides `(s0, s1)`, and you want it as one axis of 6. Write the six positions in row-major order in terms of `s0` and `s1`, and write the gaps between neighbors. One axis has one stride. What must `s0` be? Then turn it around: one axis of 6 with stride `s`, shown as shape `(3, 2)`. Which strides does the address formula force, and can that ever fail?

---

The procedure of the statement has two cursors that both move from right to left: one over the old axes, one over the new axes. Neither ever moves back. A chunk is described by two numbers, and the only question at an old axis is whether the axis at its left continues the run: one step along it must land exactly behind the `count` elements collected so far, which lie `base` apart.

---

When a chunk is finished it is a one-axis tensor of `count` elements with stride `base`, and splitting that is the easy direction. The new axes cut it from the right: the first one steps `base`, the next one steps over everything the first covers, and so on. `covered` is the number of elements one step of the next new axis has to skip. If the new axes overshoot `count`, the last one taken wanted elements from the next chunk.

---

Axes of size 1 are where an implementation that is right on every other input differs from PyTorch. An old axis of size 1 has a stride that is never used, so it is not compared with anything: it joins the chunk at its right. A new axis of size 1 is taken by the chunk at its right even when that chunk is already covered. Run the tensor of the intuition check through your loop by hand for `m.view(1, 3, 2)` and compare with the strides given there.

---

`reshape` asks the same question as `view` and differs only in what it does with "no". The copy must own its storage, so it is not a view of anything: build the result over the storage of the clone with the tensor constructor. `flatten` and `unflatten` compute a shape and call one of the two.
