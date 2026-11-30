For `is_contiguous`, ask what the stride of an axis has to be so that one step along it lands exactly behind the block of elements that the axes to its right cover. Then ask which strides are never multiplied by anything but 0 in the address formula. Those cannot make a tensor fail the test.

---

Run the test by hand on `x[1:]`, on `x[:, 1:]`, and on a tensor of shape `(4, 0)` with strides `(1, 4)`. The first passes at offset 4, the second fails with the strides of a contiguous tensor, and the third has no element that could be out of place.

---

`copy` does not need to know anything about shapes beyond what `strided_positions` already handles. The `k`-th element of `dst` and the `k`-th element of `src` are the same index, because both walks are in row-major order over one shape. So the kernel is two walks side by side, one read and one write per step.

---

`clone` is three things in order: a new tensor of the same shape and dtype on the same device, which is contiguous because every factory result is; the `View` of each tensor; one call of the device's `copy`. Nothing in it depends on whether `self` is contiguous.
