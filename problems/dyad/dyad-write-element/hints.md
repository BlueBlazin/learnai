Which storage position does `x[1, 2]` name? You already have code that answers this for any tensor, with any strides and offset. Look at what `x[1, 2]` returns in your library and at the fields of that result.

---

`self[index]` with an integer for every axis is a 0-d view, and the address formula with no indices left is the offset alone. The position to write is that view's `_offset`. It already includes the offset of `self`, so nothing is added to it.

---

The tensor does not store the value. It hands the storage's buffer, the position, and the value to the storage's device, as `item()` does for a read. The device casts.

---

Decide which path a call is on before anything is written, in the order the statement lists them. Two of the three later paths can only be told apart after `self[index]` exists: one looks at the value, the other at the number of axes of the view.

---

The count goes up on the storage, and `_version` of a tensor only reads it there. If a tensor kept the number, a view made before the write would never hear of it.
