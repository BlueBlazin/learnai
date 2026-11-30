After this lesson `x[1, 2] = 5.0` writes one element, through a tensor or through any view of it. This lesson is in the memory group. It is short, and it lets you watch what the previous lesson could only claim: a view and its base read the same cells.

## What is already in your file

From the earlier lessons, this one uses:

- your `__getitem__`: for an index of integers and slices, `self[index]` is a view, and the `_offset` of a 0-d view is the storage position of its one element;
- `_index_tuple(index)`, which reads an index as a tuple of items, and `_has_tensor_index(index)`, which is true when that tuple holds a list, a tuple, a Python bool, or a tensor other than a 0-d int64 tensor;
- `device.write(buffer, position, value)`, which casts the value to the buffer's dtype and stores it;
- the `_version` of a `Storage`, which has been 0 since the first lesson.

New and complete in the starter: `_check_number(value, dtype, unpack=False)` raises for the Python numbers PyTorch refuses to store in a dtype, and returns `None` for the others.

Search the file for the comment line `# ---- dyad-write-element ----`: the stubs sit under it in one place.

## Mental model

A write of one element needs no new arithmetic. `x[i, j]` with an integer for every axis is a 0-d view, and its offset is the position of the element. Writing means handing that position and the value to the device.

The cell that changes belongs to the storage, and no tensor owns it. Every tensor whose record covers the cell reads the new value from then on: the base, the view that was written through, and views that were made earlier through some other index. This is **aliasing**. Nothing is told about the write and nothing is updated, because there is one copy of the number.

Code that holds a view sometimes has to know whether the cells under it have changed. For that the storage counts its writes in `_version`. The count is kept on the storage and not on a tensor, for the same reason the cells are: a write through one tensor must be visible to all of them.

> [!CHECK `x = dd.tensor([[1, 2, 3], [4, 5, 6]])`, then `row = x[1]` and `col = x[:, 2]`, then `row[2] = 0`. What are `col.tolist()` and `col._version`?]
> `[3, 0]` and `1`. `row[2]` is the cell at $3 + 2 \cdot 1 = 5$, and `col` covers cells 2 and 5, so it reads the 0. It does not matter that `col` was made before the write or that the write went through another view. The answer `[3, 6]` with version 0 treats `col` as a tensor with numbers of its own.

## Specification

```python
class Tensor:
    @property
    def _version(self): ...
    def __setitem__(self, index, value): ...
```

### `_version`

A property that returns the `_version` of the tensor's storage. A tensor keeps no count of its own, so every tensor over one storage reports the same number, and a new tensor reports 0.

### `__setitem__(index, value)`

Python calls it for `x[index] = value`. In this lesson it writes in exactly one situation: `index` holds integers and slices, the view `self[index]` is 0-d, and `value` is a Python number. Then:

1. write `value` at that view's offset with the device's `write`, which casts it: `2.7` written into an int64 tensor is stored as `2`, and `0.1` into a bool tensor as `True`;
2. raise the storage's `_version` by 1.

Before the write, call `_check_number(value, self.dtype, unpack=True)`. It raises `RuntimeError` for a nan, an infinity, or a float out of range into int64, and for a finite float beyond float32 into float32, `ValueError` for an int outside int64, and `TypeError` for a value that is not a number. Then nothing is written.

Build the view with `self[index]`. An index that `self[index]` refuses then raises the same error here (`IndexError` for an integer out of range, for too many items, and for a float), nothing is written, and `_version` stays as it was. For an index with `None` or `...` that error is `NotImplementedError` until the next lesson.

Three other calls belong to later lessons. For now each raises `NotImplementedError`, writes nothing, and leaves `_version` alone:

- `_has_tensor_index(index)` is true: the lesson `dyad-index-put`. Test this first, before `self[index]`.
- `value` is a tensor: the lesson `dyad-inplace` copies it into the view.
- `self[index]` has one or more axes, as in `x[0] = 1.0` on a matrix: `dyad-inplace` fills the view. The number of axes decides and not the number of elements, so `x[:1] = 1.0` on a vector of length 1 is this path too.

Write each of the three as one line, `raise NotImplementedError`. Those lessons replace exactly those lines.

## Example

`x` is the tensor of the previous lesson: int64, shape `(2, 3, 4)`, elements `0` to `23` in row-major order, offset 0, strides `(12, 4, 1)`.

```python
v = x[1, ::2, 1:]       # offset 13, shape (2, 3), strides (8, 1)
w = x[:, 2]             # offset 8,  shape (2, 4), strides (12, 1)
v[1, -1] = 99
```

1. **The view.** `v[1, -1]` is `v[1, 2]`, a 0-d view at offset $13 + 1 \cdot 8 + 2 \cdot 1 = 23$.
2. **The write.** The device stores `99` in cell 23, and the storage's `_version` goes from 0 to 1.
3. **Through the base.** `x[1, 2, 3]` is the cell at $1 \cdot 12 + 2 \cdot 4 + 3 = 23$, so `x[1, 2, 3].item()` is `99`.
4. **Through another view.** `w` covers cells 8 to 11 and 20 to 23. `w.tolist()` is `[[8, 9, 10, 11], [20, 21, 22, 99]]`, though `w` was made before the write.
5. **The count.** `x._version`, `v._version`, and `w._version` are all `1`.

```python
x[0, 0, 0] = 2.7        # cell 0 now holds 2, and all three versions are 2
x[2, 0, 0] = 1          # IndexError: nothing is written, the versions stay 2
x[0] = 1.0              # NotImplementedError for now: a view with axes
```

## Constraints

- After each write the base and its views are compared with PyTorch 2.15 exactly: every value with its Python type, and `_version`.
- Values that are written are Python bools, ints, and floats. Values that `_check_number` refuses are compared with PyTorch on the kind of error.
- Tests write through tensors built directly with unusual strides and offsets, through views of views, and on a device whose buffers cannot be indexed.
- A call that a later lesson handles may raise `NotImplementedError` with nothing written, or give PyTorch's result. Tests accept both, because this lesson's cases are rerun on your later files.
- A string as an index item is not tested.
- No NumPy and no PyTorch in your file.

## Why this matters

Aliasing is what makes views useful in PyTorch and what makes them dangerous. `x[:, 0] = 0` and `x[mask] = value` work because a write through a view changes the tensor behind it. For the same reason a function that modifies its argument in place can change tensors that its caller holds under other names, with no error.

PyTorch keeps the same counter in the same place: every view of a storage shares one version counter, and each in-place operation raises it. Autograd records the counter when it saves a tensor for the backward pass and refuses to continue if the number has moved, with the error "one of the variables needed for gradient computation has been modified by an inplace operation". The `nabla` module builds on the field you add here.
