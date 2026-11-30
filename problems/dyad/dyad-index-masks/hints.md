Take `x = dd.arange(12).view(3, 4)` and the mask `x > 9`, and write down `x[mask]` by hand. Then write the index tensors `i` and `k` for which `x[i, k]` is the same result. Compare your `i` and `k` with what `mask.nonzero()` returns.

---

`_expand_masks` only rewrites the index. It selects nothing and computes no position: the previous lesson does both once the index holds int64 tensors alone. So the function is one pass over the items in which most items are copied, and a mask is replaced by as many items as it has axes.

---

To check a mask against the axes it covers, you need the number of the axis of `t` where it starts. Keep a counter as you walk the items, and ask of each item how many axes of `t` it uses: an integer, a slice, and an index tensor one, `None` none, a mask one per axis of its own. For `...` count from the other end: it is followed by items whose use you can add up.

---

A Python bool and a 0-d mask are one case once the bool is a tensor. Reduce that case to the one you have: give `t` an axis of size 1 at the counter, and give the mask one axis. After that the mask covers an axis of its own size like any other, and `nonzero` returns one row for `True` and none for `False`.

---

For `_list_index`, let `dd.tensor` look at the list first and tell you its dtype. Only one dtype means "this list is a mask". For every other list ask `dd.tensor` again, for the dtype PyTorch gives a list in an index. Do not test for an empty list: check what the second call returns for `[]`.
