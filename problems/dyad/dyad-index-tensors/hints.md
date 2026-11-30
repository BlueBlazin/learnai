Work on paper first, for `x` of shape `(3, 4)` with strides `(4, 1)` and `x[:, dd.tensor([3, 0])]`. Write the storage position of each of the six selected elements, then write the same six numbers as the sum of two small tensors that broadcast. One of them depends only on the row and the other only on the index tensor. That sum is all `_index_positions` computes.

---

Do the work in two passes, as the two helpers divide it. The first pass only sorts the items of the index: what goes into an ordinary basic index, and which tensor belongs to which axis of the view that the basic index returns. Count axes as you go: an integer uses an axis of `x` and leaves none in the view, a slice uses one and leaves one, `None` uses none and leaves one, `...` stands for all the axes nobody else named, and a mask with two axes uses two.

---

In the second pass every axis of the source is one of two kinds, so the positions are a sum with one term per axis. The only question is the shape of each term. Decide the shape of the result first: where the block of index axes starts, and which result axis each axis taken whole becomes. A term for an axis taken whole has its size on its own result axis. A term for an indexed axis has the index tensor's shape, followed by one axis of size 1 for every result axis that comes after the block.

---

For the rule about the block, list the source axes that carry an index tensor. They are adjacent when the last minus the first, plus one, is their count. Check your reading of the rule on `y[:, i, 0, k]` and `y[:, i, None, k]` from the statement: the first is adjacent and the second is not, although both have one item between `i` and `k`.

---

`_checked_index` needs to know only the smallest and the largest element of the index tensor, and two reductions give them without bringing the tensor to the host. Negative elements are wrapped with tensor operations too. For a mask, call the `nonzero` you wrote: its column `c` is the index tensor for the mask's axis `c`, and it is already in range. What is left to check for a mask is its shape against the axes it covers.
