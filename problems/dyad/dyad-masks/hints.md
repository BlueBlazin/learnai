For the kernel, put your `binary` kernel beside the docstring of `where` in `Device`. There is one more record to walk, and no function to apply: at each step the condition's cell decides which of two cells is copied.

---

For `dd.where`, list which of the steps of `_binary_op` involve the condition and which do not. It has a dtype of its own that is checked and never changed, so it stays out of promotion. It has a shape and a device like any operand, so it takes part in the broadcast and in the choice of device.

---

`masked_fill` needs no loop and no kernel of its own. Write down what `dd.where(mask, a, b)` would have to be given as `a` and as `b` to produce it. Then ask what dtype `result_type` gives for your `a` and `b`, and what has to be true of `a` for that to be the dtype of `self` every time, also when `self` is int64 and the value is `2.7`.

---

For `nonzero`, separate two questions. Which elements are nonzero is a question about values, and the library can already answer it for a whole tensor at once, in the tensor's own row-major order, as a new tensor whose storage holds exactly its elements. What the index of the `k`-th element is in row-major order is a question about the shape alone, and it needs no storage at all. One download connects the two.
