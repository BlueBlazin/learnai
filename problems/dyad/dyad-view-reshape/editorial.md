## The idea

A tensor's shape is a way of grouping positions. A view under a new shape has to find, for the new grouping, strides that reach the same cells in the same order, and it cannot move a cell.

Splitting is always possible. An axis of size $n$ and stride $s$ is the positions $p, p + s, \ldots, p + (n - 1)s$. Read as shape $(a, b)$ with $ab = n$, element $(i, j)$ is number $ib + j$ of that list, at $p + i \cdot bs + j \cdot s$. The strides are $(bs, s)$.

Merging is the same equation read backward, and it has a condition. Axes with sizes $(n_0, n_1)$ and strides $(s_0, s_1)$ are one axis of stride $s_1$ exactly when $s_0 = n_1 s_1$. Otherwise the positions come in runs of $n_1$ with a different gap between runs, and no single stride produces them.

So the old axes fall into chunks, maximal runs of axes that satisfy the merge condition pairwise. Each chunk is one evenly spaced list of positions, and different chunks are unrelated. The new shape is a view when it cuts every chunk into whole new axes. The invariant of the walk: when a chunk is finished, `count * base` is the distance one step of the next old axis would have to cover to continue it, and `covered * base` is the stride the next new axis gets.

## Reference solution (Python)

```python
def _view_strides(old_shape, old_strides, new_shape):
    if math.prod(old_shape) == 0:
        same = tuple(old_shape) == tuple(new_shape)
        return tuple(old_strides) if same else _contiguous_strides(new_shape)
    if not old_shape:
        return (1,) * len(new_shape)  # a 0-d tensor viewed with axes of size 1
    new_strides = [0] * len(new_shape)
    v = len(new_shape) - 1  # the next new axis to place
    base = old_strides[-1]  # the spacing of the current chunk
    chunk_numel = view_numel = 1  # elements in the chunk, and covered by new axes so far
    for d in range(len(old_shape) - 1, -1, -1):
        chunk_numel *= old_shape[d]
        chunk_ends = d == 0 or (old_shape[d - 1] != 1 and old_strides[d - 1] != chunk_numel * base)
        if chunk_ends:
            while v >= 0 and (view_numel < chunk_numel or new_shape[v] == 1):
                new_strides[v] = view_numel * base
                view_numel *= new_shape[v]
                v -= 1
            if view_numel != chunk_numel:
                return None
            if d > 0:
                base = old_strides[d - 1]
                chunk_numel = view_numel = 1
    return tuple(new_strides) if v == -1 else None
```

One loop over the old axes carries the chunk as `chunk_numel` and `base`. At each axis it asks whether the chunk ends there: at axis 0, or where the axis to the left has a size other than 1 and a stride other than `chunk_numel * base`. A finished chunk is handed to the inner `while`, which gives new axes the strides `base`, `base` times the size of the first, and so on, exactly as splitting a single axis does. `view_numel != chunk_numel` is the refusal: the new axes took more than the chunk holds, so the last one spans into the next chunk. The function returns `None` instead of raising, because its two callers want different things from "no".

`_infer_size` replaces a `-1` and checks the count of elements. The methods are thin:

```python
def view(self, *shape):
    shape = _infer_size(_unpack(shape), self.numel())
    strides = _view_strides(self.shape, self._strides, shape)
    if strides is None:
        raise RuntimeError("view size is not compatible with input tensor's size and stride ...")
    return self._make_view(shape, strides, self._offset)

def reshape(self, *shape):
    shape = _infer_size(_unpack(shape), self.numel())
    strides = _view_strides(self.shape, self._strides, shape)
    if strides is None:
        return Tensor(self.clone()._storage, shape)
    return self._make_view(shape, strides, self._offset)
```

`Tensor(self.clone()._storage, shape)` lays the new shape over the clone's storage with contiguous strides. The clone holds the elements in row-major order of the old shape, which is the row-major order of the new one. `flatten` returns `self` for a single axis and otherwise calls `reshape` with the merged shape. `unflatten` infers a `-1` against the size of one axis and calls `view`. It refuses empty sizes before anything else, as PyTorch does: the product of no sizes is 1, so without that test `unflatten(1, ())` would remove an axis of size 1.

## Common mistakes

- **Contiguity required** (`view_requires_contiguous`). `if not self.is_contiguous(): raise` is the rule in most people's heads. It refuses `t.view(3, 2, 2, 2)` of the statement and every split of a stepped or transposed tensor, each of which PyTorch does without a copy.
- **Contiguity never checked** (`view_never_refuses`). Treating all old axes as one chunk accepts `t.view(3, 8)` and returns strides `(8, 1)` over a storage in which those elements are not in that order. The values are wrong and nothing raises.
- **Contiguous strides for the new shape** (`strides_as_if_contiguous`). The test for a view is right and the strides forget `base`. Every view of a contiguous tensor passes. `x[:, :, ::2].view(6, 2)` gets `(2, 1)` where `(4, 2)` is right.
- **A size-1 old axis that ends a chunk** (`size_one_axis_ends_chunk`). The stride of an axis of size 1 is arbitrary, and comparing it refuses views that exist: shape `(3, 1, 2)` with strides `(4, 7, 2)` is six elements 2 apart.
- **New axes of size 1 left over** (`leading_ones_refused`). Without `or new_shape[v] == 1` a chunk stops taking axes when it is covered, and a new shape that begins with 1 has an axis nobody takes. Where the size-1 axis sits between two chunks it is taken by the wrong one and gets another stride than PyTorch's.
- **No case for empty tensors** (`empty_tensor_refused`). With a count of 0 the walk compares strides with 0 and refuses views that PyTorch gives, such as `view(2, 0)` of a tensor of shape `(2, 0)`. PyTorch handles a tensor with no elements before the walk, and so must the port.
- **`-1` by floor division** (`minus_one_not_dividing`). `24 // 5` is 4, and `view(5, -1)` then asks for 20 elements.
- **`reshape` that always copies** (`reshape_always_copies`). The values are right. A write through the result never reaches the input, where PyTorch's does, and every reshape costs a copy.
- **A view of the copy** (`reshape_copy_is_a_view`). `self.clone().view(shape)` has the right cells and a `_base`, the clone that nothing else refers to. The result of a copying reshape owns its storage.
- **New strides over the old storage** (`reshape_copy_keeps_layout`). When no view exists, returning one anyway with contiguous strides reorders the elements: `t.reshape(3, 8)[0]` reads cells 0 to 7.
- **A new view from `flatten` of one axis** (`flatten_one_axis_new_view`), **`self` from `view` with the same shape** (`view_unchanged_is_self`). PyTorch returns the tensor itself in the first case and a new view in the second, and the tests compare both.

## Complexity

`view` is $O(\text{ndim})$ in the two shapes and reads no element. `reshape` is the same when it returns a view, and one `copy` kernel call of $O(n)$ when it does not. The cost of a reshape is therefore decided by the strides of its input, which is the reason to know the rule.

## In the wild

Put your functions beside PyTorch's.

- **The same.** `_view_strides` is `computeStride_impl` in `aten/src/ATen/TensorUtils.cpp`: one backward loop over the old axes that accumulates `tensor_numel`, ends a chunk at axis 0 or where the old stride differs from `tensor_numel * chunk_base_stride` and the old size is not 1, assigns `view_numel * chunk_base_stride` to new axes, and returns nothing when `view_numel != tensor_numel`. `reshape` in `aten/src/ATen/native/TensorShape.cpp` infers the shape, calls `computeStride`, and on failure returns `at::_unsafe_view(self.clone(at::MemoryFormat::Contiguous), shape)`: a clone laid out contiguously and reshaped without being recorded as a view, which is why the copy has no base. `flatten` in the same file returns `self.reshape({1})` for a 0-d tensor, `self` when the two axes are equal, and a `reshape` otherwise. `unflatten` ends in `view`.
- **Different.** When a view exists, PyTorch's `reshape` does not call `view`. It calls `_reshape_alias`, an operator that takes the shape together with the strides `computeStride` just returned. Your `reshape` hands the strides it computed to `_make_view`, which gives the same record.

The `-1` is resolved by `infer_size_impl` in `aten/src/ATen/InferSize.h`, with the errors your `_infer_size` raises.
