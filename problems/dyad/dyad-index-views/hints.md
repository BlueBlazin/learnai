Write the address formula for an element of `x[i]`, as a function of the remaining indices. One term of the sum no longer depends on any index. Where can a constant term of an address live?

---

For a slice, list the old indices it keeps: `start`, `start + step`, `start + 2 * step`, and so on. The new index `k` stands for the old index `start + k * step`. Put that into the term `index * stride` and split it into the part with `k` and the part without.

---

Walk the index items left to right. Item `d` belongs to axis `d`. An integer adds to one running offset and contributes nothing to the new shape and strides. A slice adds to the offset and contributes one size and one stride. When the items run out, the remaining axes are copied unchanged. Build the new shape and strides as lists and the new offset as one number.

---

Do not clamp a slice by hand. `slice(5, None).indices(3)` is `(3, 3, 1)`: Python has already worked out what `x[5:]` means on an axis of size 3, and `len(range(3, 3, 1))` is the size 0 you need.

---

`_base` of a new view depends on one question about `self`: was `self` made as a view? If not, `self` owns the storage. If it was, its own `_base` already names the owner.
