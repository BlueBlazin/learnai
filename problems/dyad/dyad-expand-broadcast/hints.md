Take the tensor `c` of the statement, with three cells, and the element `[i, j]` of `c.expand(3, 4)`. Write its address with the formula of the first lesson. Which stride must multiply `j` so that the four elements of a row are one cell? No other value works, and no cell has to be written.

---

Do `broadcast_shapes` for two shapes first, on paper, with the shapes written right-aligned. A column has three outcomes: equal sizes, a 1 beside something, and an error. Then ask what changes for a third shape. Nothing does if you broadcast the third shape against the result of the first two, because that result already holds the one size that is not 1 in every column, when there is one.

---

In `expand`, go from the last axis of the result to the first, as the statement does. Position `i` of `sizes` lies over axis `i - (len(sizes) - ndim)` of the tensor, and a negative number there means the axis is new. The order matters only for new axes: the stride of a new axis of size 1 is computed from the size and stride of the result axis to its right, so that one must already be final.

---

A new leading axis and an existing axis of size 1 go through the same two questions once the new axis has its starting size 1 and its starting stride: is the size asked for the size it has (or `-1`, which a new axis may not use), and if not, is the size it has 1? Stretching sets the stride to 0 and forgets the old one, which is why `r.expand(1, 2, 3)` has strides `(0, 0, 1)`: axis 0 takes $2 \cdot 0$ from its stretched neighbor.
