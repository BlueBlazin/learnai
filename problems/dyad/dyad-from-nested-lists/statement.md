After this lesson `dd.tensor([[1.5, 2, -3], [4, 5, 6]])` works: your library builds a tensor from a number or from nested lists, with the shape, the dtype, and the storage PyTorch would give it. This lesson is in the memory group. From here on, tests and your own experiments make tensors this way.

## What is already in your file

From the earlier lessons, this one uses:

- `Storage(device, dtype, values=flat)`, which uploads a flat list and casts every value to the dtype;
- `Tensor(storage, shape)`, which without strides is laid out with the contiguous strides of the shape, at offset 0;
- `_find_device(spec)`, which turns `None`, a registered name, or a `Device` into a `Device`;
- `DType.category`, which orders the kinds of dtype: 0 for bool, 1 for integers, 2 for floats.

Search the file for the comment line `# ---- dyad-from-nested-lists ----`: the stubs sit under it in one place.

## Mental model

A storage is flat and nested lists are not, so making a tensor means choosing an order for the cells. PyTorch's order is **row-major**: walk the nesting depth first and write each number down as you meet it. The last index then moves fastest, and one row is finished before the next begins.

![The six numbers of a nested list land in the storage row by row, and the record that reads them back has the contiguous strides of shape `(2, 3)`.](assets/row-major.svg)

The **shape** is the nesting itself: the length of the outer list, then the length of the lists inside it, and so on down to the numbers. A bare number has shape `()`. The lists at one depth must agree, because a tensor is a full grid.

A new tensor gets the contiguous strides of its shape and offset 0. That is the one record under which the address formula visits the cells in the order they were written. Nothing else has to be stored to find an element again.

The **dtype**, when none is given, comes from the kinds of all the values, and the highest kind wins.

> [!CHECK What are the dtype and the elements of `dd.tensor([[True, 2], [0, False]])`?]
> int64, and `[[1, 2], [0, 0]]`. One int anywhere outranks the bools, so every value is cast to int64 and `True` is stored as `1`. The dtype does not come from the first value, which would give bool and turn the `2` into `True`. It does not depend on the order of the values at all.

## Specification

```python
def tensor(data, dtype=None, device=None): ...
def _scalar_dtype(value): ...
def _flatten_nested(data): ...
```

### `tensor(data, dtype=None, device=None)`

Builds a tensor from a number or from nested lists or tuples.

- **Shape.** The nesting: `[[1, 2, 3], [4, 5, 6]]` has shape `(2, 3)`, a bare number has shape `()`, `[]` has shape `(0,)`, and `[[], []]` has shape `(2, 0)`.
- **Storage.** The result owns a new storage that holds exactly the elements in row-major order, with contiguous strides and offset 0. Its `_base` is `None`.
- **Dtype inferred.** Without `dtype`, the result has the dtype of the highest category among the values, each judged by `_scalar_dtype`: all bools give `bool`, bools and ints give `int64`, and one float anywhere gives `float32`. No values at all give `float32`.
- **Dtype given.** With `dtype`, every value is cast to it: `1.7` to int64 is `1`, and `0.1` to bool is `True`.
- **Device.** `device` goes through `_find_device`, and the storage is made on the device it returns.
- **Ragged nesting** is refused. Lists at one depth that differ in length raise `ValueError` (`[[1, 2], [3]]`). A number where the other elements at its depth are lists, or the reverse, raises `TypeError` (`[[1, 2], 3]`).

### `_scalar_dtype(value)`

Returns the dtype PyTorch gives a Python scalar: `bool` for a Python bool, `int64` for an int, `float32` for a float. Anything else raises `TypeError`. A Python bool is also an `int` to `isinstance`, so the order of the tests matters. Two later lessons call this helper by name. Keep its name and meaning.

### `_flatten_nested(data)`

The helper the reference uses for the first two points: it returns the pair `(shape, flat)`, the shape of the nesting and the values in row-major order, uncast. Write it, or leave its stub alone and structure `tensor` your own way. Nothing else calls it, and no test does.

## Example

```python
import dyad as dd

t = dd.tensor([[1.5, 2, -3], [4, 5, 6]])
t.shape, t.stride(), t.storage_offset()  # (2, 3), (3, 1), 0
t.dtype                                  # dyad.float32
t._storage.tolist()                      # [1.5, 2.0, -3.0, 4.0, 5.0, 6.0]
```

1. **The shape.** The outer list has 2 elements and each of them has 3: `(2, 3)`.
2. **The flat values.** Depth first: `1.5, 2, -3`, then `4, 5, 6`.
3. **The dtype.** `1.5` is a float, category 2. The ints are category 1. The highest is float, so `float32`.
4. **The storage.** Six float32 cells. The upload casts `2` to `2.0`.
5. **The record.** Shape `(2, 3)`, contiguous strides `(3, 1)`, offset 0. Element `(1, 0)` is at $0 + 1 \cdot 3 + 0 \cdot 1 = 3$, the cell that holds `4.0`.

Work the next one out before you run it: the shape, the strides, and the storage of `dd.tensor([[[1, 2]], [[3, 4]], [[5, 6]]])`. The first public case has tensors like it.

```python
dd.tensor(7).shape                          # ()
dd.tensor([[], []]).shape                   # (2, 0)
dd.tensor([0.1]).item()                     # 0.10000000149011612
dd.tensor([1.7, -1.7], dtype=dd.int64).tolist()   # [1, -1]
dd.tensor([[1, 2], [3]])                    # ValueError
```

## Constraints

- Results are compared with PyTorch 2.15 exactly: shape, dtype, strides, offset, and every value with its Python type.
- The values are Python bools, ints inside the int64 range, and floats. The docstrings of `tensor` and `_flatten_nested` say what the reference does with an int outside that range and with a string. Neither is tested.
- Ragged data in the tests differs in length only, or in depth only. When both differ, PyTorch raises whichever error it meets first on its walk, and the reference raises `TypeError`.
- No ragged data in the tests begins with an empty list at any depth: PyTorch takes the shape from the first element at each depth and checks nothing more when that shape holds a 0 (`torch.tensor([[], [1, 2]])` has shape `(2, 0)`), where the reference raises.
- Nesting is at most 4 deep, with at most a few hundred values.
- No NumPy and no PyTorch in your file.

## Why this matters

`torch.tensor(data)` is how most tensors in tests, notebooks, and bug reports are made, and its rules are the ones above. Row-major order is also the order of `.view`, `.flatten`, and `.reshape`: flattening a fresh tensor is free because its cells are already in that order.

The dtype rule explains a common surprise. `torch.tensor([1, 2, 3])` is an int64 tensor, and `.mean()` raises an error on it, where `torch.tensor([1., 2, 3]).mean()` is `2.0`: one decimal point changed the dtype. The default float is float32, not Python's float64, which is why `torch.tensor([0.1]).item()` is not `0.1`.
