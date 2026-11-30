## The idea

The address of an element is the offset plus one term per axis, `index * stride`. Addition is commutative, so the order in which the axes are listed carries no information about memory. An axis is a pair, its size and its stride. The five operations of this lesson edit the list of pairs and leave the offset alone:

- `permute` reorders the pairs,
- `transpose` and `mT` swap two of them,
- `squeeze` deletes pairs whose size is 1,
- `unsqueeze` inserts a pair whose size is 1.

A pair of size 1 only ever contributes $0 \cdot \text{stride} = 0$ to an address, which is why deleting or inserting one changes nothing that can be read. The invariant for the whole lesson: the set of cells and the cell of each element stay the same, and only the names of the indices change.

The worked example of the statement follows from this. `x` has pairs `(2, 12)`, `(3, 4)`, `(4, 1)`. `x.permute(2, 0, 1)` lists them as `(4, 1)`, `(2, 12)`, `(3, 4)`: shape `(4, 2, 3)`, strides `(1, 12, 4)`. Check with the element from the statement: $3 \cdot 1 + 1 \cdot 12 + 2 \cdot 4 = 23$. The inverse rotation `x.permute(1, 2, 0)` has shape `(3, 4, 2)` and strides `(4, 1, 12)`.

## Reference solution (Python)

```python
def permute(self, *dims):
    dims = _unpack(dims)
    if len(dims) != self.ndim:
        raise RuntimeError(...)
    dims = [_normalize_dim(d, self.ndim) for d in dims]
    if len(set(dims)) != len(dims):
        raise RuntimeError("permute(): duplicate dims are not allowed.")
    return self._make_view(
        [self.shape[d] for d in dims], [self._strides[d] for d in dims], self._offset
    )
```

`dims` is read as a list of sources: position `k` of the result is filled from axis `dims[k]`. The duplicate test runs after the negative entries are wrapped, so `(2, -1, 0)` is caught. With the right length and no duplicates, every axis is named once.

`transpose` builds the identity order, swaps two entries, and calls `permute`. `mT` is `transpose(-2, -1)`.

```python
def squeeze(self, dim=None):
    if dim is None:
        chosen = range(self.ndim)
    else:
        dims = dim if isinstance(dim, (tuple, list)) else (dim,)
        chosen = [_normalize_dim(d, self.ndim) for d in dims]
        if len(set(chosen)) != len(chosen):
            raise RuntimeError("dim appears multiple times in the list of dims")
    keep = [d for d in range(self.ndim) if not (d in chosen and self.shape[d] == 1)]
    return self._make_view(
        [self.shape[d] for d in keep], [self._strides[d] for d in keep], self._offset
    )
```

One condition serves all three forms: an axis is dropped when it was chosen and its size is 1. `squeeze()` chooses every axis. A chosen axis of another size fails the second half of the test and stays.

```python
def unsqueeze(self, dim):
    dim = _normalize_dim(dim, self.ndim + 1)
    stride = self.shape[dim] * self._strides[dim] if dim < self.ndim else 1
    return self._make_view(
        self.shape[:dim] + (1,) + self.shape[dim:],
        self._strides[:dim] + (stride,) + self._strides[dim:],
        self._offset,
    )
```

`dim` is a position in the result, which has `ndim + 1` axes, so it is wrapped against `ndim + 1`. The stride is the span of the axis that now follows the new one, the value a row-major layout of the new shape would have there.

## Common mistakes

- **The inverse permutation** (`inverse_permutation`). Writing `shape[dims[k]] = self.shape[k]` sends axis `k` to position `dims[k]`. That is `permute` with the inverse of `dims`. Every swap of two axes is its own inverse, so `transpose`, `mT`, and any test on a matrix pass. `x.permute(2, 0, 1)` on shape `(2, 3, 4)` returns shape `(3, 4, 2)` where `(4, 2, 3)` is right.
- **Swapping sizes without strides** (`transpose_keeps_strides`). The shape is right and the strides are the old ones, so the cells are read in row-major order under a new shape. That is a reshape, not a transpose: for `[[0, 1, 2], [3, 4, 5]]` it gives `[[0, 1], [2, 3], [4, 5]]` where the transpose is `[[0, 3], [1, 4], [2, 5]]`.
- **`mT` as `transpose(0, 1)`** (`mT_swaps_first_two`). The same for a matrix, wrong for a batch of matrices, where the matrix axes are the last two.
- **`squeeze(dim)` on an axis that is not 1.** Raising (`squeeze_refuses_other_sizes`) breaks code that squeezes a batch axis without knowing whether the batch has one item. Dropping the axis anyway (`squeeze_drops_other_sizes`) keeps the offset and so silently selects index 0 of that axis.
- **`squeeze(dim)` removing every axis of size 1** (`squeeze_dim_drops_all`). The argument must limit which axes are candidates.
- **`unsqueeze` with a negative `dim` wrapped against `ndim`** (`unsqueeze_negative_off_by_one`). `unsqueeze(-1)` then inserts before the last axis: shape `(2, 3, 1, 4)` where `(2, 3, 4, 1)` is right. The result has `ndim + 1` positions, and `-1` means the last of those.
- **Stride 1 for the new axis** (`unsqueeze_stride_one`). Every read is still right. The record no longer matches PyTorch's, which shows in `stride()`.
- **Returning `self` when nothing changes** (`unchanged_view_is_self`). `x.transpose(1, 1)` and `x.squeeze(0)` on an axis that is not 1 have the record of `x`. PyTorch still returns a new view there, with `_base` set, and so does every function here, because each one ends in `_make_view` without asking whether anything changed.
- **Copying** (`permute_copies`). Building a new tensor with the elements in their new order returns the right values and loses the view: a write to the result no longer reaches `x`, and the cost grows with the number of elements.

## Complexity

Each operation is $O(\text{ndim})$ time and memory and independent of the number of elements. `permute` on a tensor of a billion elements does the same work as on one of six.

## In the wild

PyTorch's `permute` is in `aten/src/ATen/native/TensorShape.cpp`. The function is two statements: it calls `_permute_size_stride_estimation(self, dims)` and returns `self.as_strided(new_sizes, new_strides)`.

- **The same.** The helper loops over the positions of the result. For each `i` it wraps the entry, `d = maybe_wrap_dim(dims[i], ndim)`, and fills `new_sizes[i] = old_sizes[d]` and `new_strides[i] = old_strides[d]`: `dims` read as a list of sources, as in your code. Duplicates are found with a `seen_dims` vector and raise "permute(): duplicate dims are not allowed.". `transpose` in the same file copies the sizes and strides, swaps both with `std::swap`, and calls `as_strided`. `unsqueeze` gets its geometry from `inferUnsqueezeGeometry`, whose stride line is `dim >= tensor.dim() ? 1 : result.sizes[dim] * result.strides[dim]`. `squeeze(self, dim)` returns a view with the geometry unchanged when the size at `dim` is not 1.
- **Different.** The helper is shared with tensors that have no strides at all. It fills `new_strides` only when the tensor has a strided layout, because sparse tensors go through the same function, and `transpose` begins by sending sparse tensors to routines of their own. The sharing is visible from Python: a dense tensor given the wrong number of dims fails with a message that starts "permute(sparse_coo): number of dimensions in the tensor input does not match".

Your `Tensor` has one layout, a strided view of a dense storage, so the pair "size and stride" is the whole description of an axis. PyTorch's front end serves several layouts under one API, and the stride arithmetic of this lesson is the branch for the dense one.

One more thing is the same in both: every one of these functions ends in the general constructor of a view. PyTorch's is `as_strided`, yours is `_make_view`. The last lesson of the memory group makes that constructor public and builds two more views on it.
