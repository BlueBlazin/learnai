Write down, for `x` of shape `(2, 3, 4)` and `x.sum(dim=1)`, which result element each source index `(i, j, k)` belongs to. Then look for a record over the result's cells, with the shape of `x`, in which index `(i, j, k)` is that element. You have already built records in which moving along an axis does not change the cell.

---

The kernel is a small change to one you have. Put your `binary` kernel next to the docstring of `reduce` and ask what the left operand is. One thing must not be optimized away: when the destination has a stride of 0, the value you stored a moment ago is the value you need now, so it has to be read from the buffer at every step and not kept from an earlier read of that index.

---

In `_reduce`, make the result first, with the shape it will be returned with, and derive the destination record from it. Two view operations you already have turn a result without the reduced axes into a record with the shape of the source. Do them axis by axis in increasing order, so that each axis goes back to the position it had. With `keepdim` the first of the two is not needed.

---

For the reductions with a start value, the result can be created already holding that value. For `amax` and `amin` no single number works for bool, int64, and float at once. Ask instead which elements of the source are certainly part of each fold: one of them can stand in for the start value, and an index expression selects exactly one per result element. It is also where a reduced axis of size 0 shows itself, and the statement says which error each case raises.

---

The methods are short once `_reduce` works. Decide for each one what is done to the tensor before the fold (a cast), which kernel operation and start value it uses, and what is done after (only `mean` does anything). For `mean`, `_reduction_dims` tells you which sizes to multiply.
