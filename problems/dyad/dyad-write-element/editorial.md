## The idea

A storage is a row of cells, and a tensor is a record that says which of them it covers. Writing one element is therefore two steps that already exist: find the cell, and ask the device to store a value in it. The previous lesson finds the cell, because `x[i, j]` with an integer for every axis is a 0-d view whose offset is the position.

The invariant is the one every read obeys: a tensor has no numbers of its own. All of them are in the storage, so a write through one tensor is at once what every other tensor over that storage reads. The version counter follows the same rule. It counts writes to the cells, so it lives where the cells live.

## Reference solution (Python)

```python
@property
def _version(self):
    return self._storage._version

def __setitem__(self, index, value):
    index = _index_tuple(index)
    if _has_tensor_index(index):
        raise NotImplementedError  # dyad-index-put
    target = self[index]
    if isinstance(value, Tensor):
        raise NotImplementedError  # dyad-inplace
    _check_number(value, self.dtype, unpack=True)
    if target.ndim > 0:
        raise NotImplementedError  # dyad-inplace
    storage = self._storage
    storage.device.write(storage.buffer, target._offset, value)
    storage._version += 1
```

- **`target = self[index]`** does all the arithmetic. The view's offset is `self._offset` plus one term per index, so a write through a view of a view lands in the right cell with no code for that case. It also raises `IndexError` for an index out of range before anything is written, and `NotImplementedError` for `None` and `...` until the next lesson makes `self[index]` accept them. After that lesson, `x[..., 0] = 1.0` on a vector works without a change here.
- **The device writes.** `storage.device.write` casts the value with the buffer's dtype, which is why `2.7` becomes `2` in an int64 tensor. The tensor never touches the buffer, so the same line works on a device whose buffers cannot be indexed.
- **The count is the storage's.** `storage._version += 1` changes one number that the base and all views read through the `_version` property.

Each of the three `raise` lines is one statement, and together they are the complete list of what later lessons change in this function. `dyad-index-put` replaces the first with `return self._setitem_tensors(index, value)`. `dyad-inplace` replaces the second with `return target.copy_(value)` and the third with `return target.fill_(value)`. The third test is on `target.ndim` and not on the number of elements: a view with axes is filled, and a fill of one element is still a fill.

The test for index tensors comes before `self[index]`, because `self[index]` with a list in it is a different operation, one that copies elements.

## Common mistakes

- **A counter on the tensor** (`version_per_tensor`). After `v = x[1:]; v[0] = 2.5`, `v._version` is 1 and `x._version` is still 0. Code that asks `x` whether its cells changed gets the wrong answer, which is the one question the counter exists for.
- **A write that does not raise `_version`** (`version_not_raised`). Nothing reads the counter yet. The lesson on in-place operations and the `nabla` module do.
- **The offset of `self` left out** (`write_ignores_own_offset`). Computing the position from the index and the strides alone is right for every tensor at offset 0. `v = x[1, ::2, 1:]; v[1, -1] = 99` then writes cell 10 where it should write cell 23.
- **Assigning into the buffer** (`write_indexes_buffer`). `storage.buffer[position] = value` skips the cast, so an `array.array` of int64 refuses `2.7`, and it fails outright on a device whose buffers are not Python sequences.
- **Writing one cell of a larger view** (`writes_first_cell_of_view`). Without the test on `target.ndim`, `x[0] = 1.0` on a matrix changes one element and reports success. Until the fill exists, the honest answer is `NotImplementedError`.

## Complexity

`self[index]` is $O(\text{ndim})$ and the write is one device call: the cost does not depend on the number of elements, and no element is copied.

## In the wild

PyTorch keeps the count in `VariableVersion`, defined in `c10/core/TensorImpl.h`, and `TensorImpl::bump_version()` raises it. The comment "NOTE [ Version Counter Sharing ]" in that file lists who shares one counter, and its first entry is that a view shares the version counter of its base.

- **The same.** One counter that a base and all its views read, raised by every in-place operation. `x._version` in PyTorch shows it, and the cases of this lesson compare your number with it. The autograd notes in PyTorch's documentation say what it is for: when a function saves a tensor for the backward pass it saves the counter's value too, and a saved tensor whose counter has grown since raises an error.
- **Different.** PyTorch's counter is an object of its own (`VersionCounter`, an atomic integer) that the base and its views all point at. It is not a field of the storage. The same note lists `x.detach()` as sharing the counter of `x`.

PyTorch has no code for writing one element either. For `x[1, 2] = 5.0`, `THPVariable_setitem_impl` in `torch/csrc/autograd/python_variable_indexing.cpp` builds the view with `applySlicing` and hands it to `at::indexing::copy_to(sliced, value)` in `aten/src/ATen/TensorIndexing.h`, which ends in `copy_` or `fill_` on the view. A write of one element is an in-place kernel on a 0-d view. Your `__setitem__` writes the cell directly because your library has no kernels yet. The lesson on in-place operations adds the paths PyTorch has, and the direct write stays as the case with no kernel call.
