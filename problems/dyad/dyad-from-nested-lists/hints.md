Define the shape of a piece of data by cases. The shape of a number is `()`. The shape of a list is its length, followed by the one shape that all of its elements share. What should happen when two elements of a list report different shapes?

---

Two shapes can differ in two ways. `(2,)` and `(3,)` have the same number of axes and different sizes: two lists of different lengths. `()` and `(2,)` have a different number of axes: a number beside a list. These are the two errors of the specification, `ValueError` and `TypeError`.

---

Row-major order needs no extra work. Visit the elements of a list in order and collect the values each one returns. The innermost lists are finished first, so the last index moves fastest.

---

For the dtype, ask `_scalar_dtype` for the dtype of every value and keep the one with the highest `category`. With no values there is nothing to compare, and the answer is `float32`.

---

`dd.tensor` does no arithmetic on strides or cells. Once it has a shape, a flat list, and a dtype, a `Storage` made from the flat list and a `Tensor` over it with that shape are the whole result.
