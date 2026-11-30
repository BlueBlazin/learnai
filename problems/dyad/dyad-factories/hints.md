Start with `zeros`, because the other factories can be built on it. It needs a shape, a dtype, a device, and a storage of the right number of cells. What does a newly allocated storage already hold?

---

`full` is `zeros` plus one device call. The device does not take a tensor: it takes the record of one, and a given method of this lesson returns that record. The dtype of the result has to be known before the storage is allocated, and a helper from the lesson on nested lists already maps a Python scalar to its dtype.

---

A negative size has to be found by looking at each size. The product of the sizes hides it: two negative sizes multiply to a positive number, and a negative size beside a 0 multiplies to 0.

---

For `arange`, settle the arguments first (`arange(end)`, the default step, the refusals), then count, then choose the dtype, then compute the elements. Count with a ceiling and not a floor: `arange(0, 5, 2)` has the elements 0, 2, 4, and $5 / 2 = 2.5$. Count with that one division. A loop that adds `step` until it passes `end` collects a rounding error with every addition and ends one element early or late.

---

With `dtype=dd.int64` and float arguments the order of two steps matters: the count uses the numbers as given, and only then are `start` and `step` truncated. `dd.tensor` already builds a 1-d tensor of a given dtype from a flat list.
