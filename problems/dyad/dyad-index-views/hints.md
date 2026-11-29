Write the address formula for an element of `x[i]`, as a function of the remaining indices. One term of the sum no longer depends on any index. Where can a constant term of an address live?

---

For a slice, list the old indices it keeps: `start`, `start + step`, `start + 2 * step`, and so on. The new index `k` stands for the old index `start + k * step`. Put that into the term `index * stride` and split it into the part with `k` and the part without.

---

Walk the index items left to right with one counter: the next axis of `self` that has not been used. An integer or a slice uses that axis and advances the counter. `None` writes a new axis into the result and does not advance it. `...` advances it past as many axes as it stands for, copying their sizes and strides. When the items run out, the axes from the counter onward are copied unchanged. Build the new shape and strides as lists and the new offset as one running number.

---

How many axes `...` stands for can be known before the walk starts: count the integers and slices in the whole index, and subtract from `ndim`. That same count, compared with `ndim`, is the "too many indices" test.

---

`__setitem__` for one element needs no new arithmetic. `self[index]` is a 0-d view, and the position of its one element is its offset.
