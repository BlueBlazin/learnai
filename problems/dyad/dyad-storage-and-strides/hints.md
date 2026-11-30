Take a tensor with two axes and compare the storage positions of elements `(i, j)` and `(i, j + 1)`, then of `(i, j)` and `(i + 1, j)`. Each pair differs by one number from the record. Which one, and does the answer depend on the shape?

---

Fix the first index at `i`. What is left is a tensor with one axis fewer: the same storage, the remaining sizes and strides, and a first element that sits `i * strides[0]` cells after the old one. `tolist()` of the whole tensor is the list of `tolist()` of these smaller tensors, and a tensor with no axes left is one cell. You never need the sum of the address formula written out: it builds up one term per level.

---

`item()` is the same read with every index equal to 0, so the position is the offset alone. It is not position 0 of the storage.

---

For the contiguous strides, start from the right. The last stride is 1, and each stride to the left of it is the stride on its right times the size on its right. A size of 0 would turn every stride further left into 0, which is why it counts as 1.
