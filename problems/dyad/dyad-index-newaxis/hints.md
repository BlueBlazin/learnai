Count before you walk. How many axes `...` stands for depends on the whole index: the number of axes of the tensor, minus the number of items that each use one. Which of the four kinds of item use an axis?

---

Walk the items left to right with one counter: the next axis of `self` that has not been used. An integer or a slice uses that axis and advances the counter. `None` writes a new axis into the result and does not advance it. `...` advances it past as many axes as it stands for. When the items run out, the axes from the counter onward are kept.

---

You already have code for integers and slices, and it works on any view. One way to use it: first make a view of `self` that only has the new axes of size 1 in place, with every other axis untouched. On that view, each `None` and each axis under `...` is a plain `:`, and what remains is an index of integers and slices.

---

The stride of an axis that `None` adds is read off `self` at the moment the walk meets the `None`: size times stride of the axis the counter points at, or 1 when the counter has run past the last axis.

---

`__setitem__` for one element needs no new arithmetic. `self[index]` is a 0-d view, and the position of its one element is its offset. Decide which of the three later paths a call is on before anything is written.
