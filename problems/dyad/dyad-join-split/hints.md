Start with `cat` of two matrices along axis 1 on paper: `a` of shape `(2, 3)` and `b` of shape `(2, 2)`. Write the shape of the result, and for each input the slice of the result that it fills. Then write that slice as a record: offset, shape, strides. You have a kernel that copies one record into another of the same shape, whatever their strides are.

---

Keep one running number in `cat`: where the next block starts along `dim`. Everything else follows from the sizes of the inputs on that axis. The checks come first and compare every input with the first one that takes part, on the number of axes and on every size except the one on `dim`.

---

The rule for the shape `(0,)` is a filter on the list, applied after the dtype is decided and before anything is compared. Test the shape, not the number of elements: a tensor of shape `(0, 3)` has no elements either, and it has to match the others like any tensor.

---

For `stack`, do not write a second copy loop. The lesson Permute, Squeeze, Unsqueeze has the view that turns a tensor of shape `(2, 3)` into one of shape `(2, 1, 3)`. Ask how many values `dim` can take when the result has one axis more than the inputs.

---

`split` with an int and `split` with a list differ only in where the list of sizes comes from. Compute the sizes first, then take the slices in one loop with a running start. `chunk` is one size handed to `split`, and `unbind` is an integer index where `split` has a slice. If a test says a piece owns its storage, something between the slice and the return made a copy.
