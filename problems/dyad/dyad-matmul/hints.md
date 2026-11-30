Start with the kernel and one cell. For `dst[t, i, j]`, write down the storage positions of the $m$ elements of `a` and the $m$ elements of `b` that the sum needs, using only each view's offset and three strides. The two lists move along different axes of their views. If your expression for either contains $n$, $m$, or $p$ as a multiplier, it assumes a contiguous layout.

---

Test the kernel on the `[!CHECK]` of the statement before writing the front end: the left operand with its two matrix strides swapped. Then give one operand a batch stride of 0. Then give `dst` an offset and a layout that is not row-major. A kernel that passes these three passes on everything the front end will hand it.

---

In the front end, do the two 1-D cases first, by making each vector a matrix with one view operation, and write down which of them happened. From then on both operands have at least two axes and the code no longer branches on the number of axes.

---

Broadcast the batch shapes, not the tensors. Slice each shape into "all but the last two" and "the last two", pass the first parts to the function that broadcasts shapes, and build each operand's target shape from the common batch shape and its own matrix shape. Broadcasting the whole shapes would compare $n$ with $m$.

---

To reach three axes, one operation merges all the batch axes, and you wrote it with the rule for when that is a view. Compute the result's shape yourself, from the batch shape and the two things you wrote down about 1-D operands, allocate the result with that shape, and hand the kernel a three-axis view of it. A fresh tensor can always be viewed that way.
