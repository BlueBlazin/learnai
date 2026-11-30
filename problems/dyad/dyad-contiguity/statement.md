After this lesson your library can tell whether a tensor is laid out in row-major order, and copy any view into a new storage with `clone()` and `contiguous()`. The copy is the second kernel of your device and the first that walks two views at once. This lesson is in the memory group.

## What is already in your file

The stubs stand under comment lines that name `dyad-contiguity`: `copy` in `PythonDevice`, after your `fill`, and three methods at the end of `Tensor`. They use:

- `strided_positions(view)`, your walk of a view in row-major order;
- the docstring of the kernel `copy(dst, src)` in `Device`, and `_PYTHON_TYPE`, the cast by typecode that `write` and `fill` apply;
- `Tensor._operand()`, the `View` of a tensor, and `zeros`, which allocates a contiguous tensor.

## Mental model

A tensor is **contiguous** when walking its elements in row-major order, last index fastest, visits the storage positions offset, offset + 1, offset + 2, and so on. Its elements then fill one unbroken block of `numel()` cells in order. A device can treat such a tensor as a plain array, and that is why the property has a name and a test.

The test follows from the address formula. Going from one element to the next along the last axis must move 1 cell, so the last stride is 1. Going one step along any other axis must skip exactly the block of elements that the axes to its right span, so its stride is the product of their sizes. Those are the contiguous strides that a new tensor gets, with two refinements that PyTorch makes and `dyad` copies:

- An **axis of size 1** is skipped. Its index is always 0, its stride is never used, and no value of that stride changes which cells are visited.
- A tensor with **no elements** is contiguous, whatever its strides.

The offset plays no part. `x[1:]` starts at cell 4 of a 3 by 4 tensor and is contiguous.

A tensor that fails the test is made contiguous by a **strided copy**: allocate `numel()` new cells and move the elements into them in row-major order. Both tensors have one shape, so the copy is two walks side by side. The `k`-th position of the source walk and the `k`-th position of the destination walk belong to the same index.

![A view `v` covers six of the twelve cells of `x`, and `v.clone()` holds those six in the row-major order of `v`.](assets/strided-copy.svg)

> [!CHECK `x` has shape `(3, 4)` and strides `(4, 1)`. Which of `x[:, 1:]` and `x[:1].permute(1, 0)` is contiguous?]
> The second. `x[:, 1:]` keeps the strides `(4, 1)` of `x`, and they are wrong for its shape `(3, 3)`: each row has 3 elements and the next row starts 4 cells on, so one cell is skipped per row. `x[:1].permute(1, 0)` has shape `(4, 1)` and strides `(1, 4)`. The stride 4 belongs to the axis of size 1 and is never used, and the four elements are cells 0, 1, 2, 3. "Same strides as a contiguous tensor" is neither needed nor enough.

## Specification

### The copy kernel

```python
class PythonDevice(Device):
    def copy(self, dst, src): ...
```

`copy(dst, src)` sets element `i` of `dst` to element `i` of `src` for every index `i`, cast to the dtype of `dst`'s buffer the way `write` casts. The two views have one shape. Each is walked by its own offset and strides, and the two buffers may have different dtypes: a float copied into an int64 buffer is truncated toward zero, and anything nonzero copied into a bool buffer is `True`.

It changes only the cells that `dst` covers, never changes `src`, and returns `None`. In this lesson `copy` is never called with a `dst` and a `src` that share cells.

### Contiguity and copies

```python
class Tensor:
    def is_contiguous(self): ...
    def clone(self): ...
    def contiguous(self): ...
```

**`is_contiguous()`** returns a `bool`, by PyTorch's test. A tensor with no elements is contiguous. Otherwise go through the axes from the last to the first with an expected stride that starts at 1. An axis of size 1 is skipped. Any other axis must have exactly the expected stride, and then the expected stride is multiplied by the size of that axis.

**`clone()`** returns a new tensor with the shape, dtype, device, and elements of `self`. It owns a new storage of exactly `numel()` cells, with offset 0, contiguous strides, and `_base` `None`, and the elements are moved by one call of the device's `copy` kernel. A write to the clone never reaches `self`.

`dyad` differs from PyTorch here in one respect. PyTorch's `clone()` keeps the strides of a tensor whose cells form one dense block, so for a 2 by 3 tensor `m`, `m.permute(1, 0).clone().stride()` is `(1, 3)` there and `(2, 1)` in `dyad`, which lays every new tensor out in row-major order so that one rule covers every result of the library. The values, shape, and dtype are PyTorch's.

**`contiguous()`** returns `self`, the same object, when `self.is_contiguous()`, and `self.clone()` otherwise. It never copies a tensor that is already contiguous.

The front end still never touches a buffer. `clone` hands the `View` of each tensor to the device, and the judge runs it on a device with opaque buffers and on one that counts kernel calls.

## Example

`x` is the int64 tensor of shape `(3, 4)` whose elements are `0` to `11` in row-major order, so each element equals its storage position.

```python
x = dd.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
v = x[:, 1::2].permute(1, 0)
v.shape, v.stride(), v.storage_offset()   # (2, 3), (2, 4), 1
```

**Is `v` contiguous?** The expected stride starts at 1. The last axis has size 3 and stride 4, and 4 is not 1, so `v` is not contiguous.

**The copy.** `v.clone()` allocates 6 cells and calls `copy(dst, src)` with `src` the view of `v` and `dst` the view of the new tensor, whose record is offset 0, shape `(2, 3)`, strides `(3, 1)`. The kernel walks both. The positions of `src` are `1, 5, 9, 3, 7, 11` and those of `dst` are `0, 1, 2, 3, 4, 5`, so cell `k` of the new storage receives the cell at the `k`-th position of `src`. Figure 1 shows the result.

```python
c = v.clone()
c._storage.tolist()                  # [1, 5, 9, 3, 7, 11]
c.stride(), c.storage_offset()       # (3, 1), 0
c._base is None                      # True
v.contiguous()._storage is not x._storage   # True: a copy
x.contiguous() is x                  # True: nothing to do
```

More tensors over the same storage, with PyTorch's answer to `is_contiguous()`. Cover the last column and apply the test to each row first:

| tensor | offset | shape | strides | contiguous |
|---|---|---|---|---|
| `x[1:]` | 4 | `(2, 4)` | `(4, 1)` | yes |
| `x[::2]` | 0 | `(2, 4)` | `(8, 1)` | no |
| `x.permute(1, 0)` | 0 | `(4, 3)` | `(1, 4)` | no |
| `x[2:, 1:]` | 9 | `(1, 3)` | `(4, 1)` | yes |
| `x[:0].permute(1, 0)` | 0 | `(4, 0)` | `(1, 4)` | yes |

In the fourth row the axis of size 1 has a stride that a contiguous layout would not have, and the test skips it. The last row has no elements.

## Constraints

- `is_contiguous()` must agree with PyTorch 2.15 on every tensor. Clones are compared with PyTorch on shape, dtype, and values, and must own a contiguous storage of exactly their elements.
- Tests call `copy` directly with `View` records that have unusual strides and offsets, a source with strides of 0, sizes of 1 and 0, no axes, and every pair of dtypes. The whole destination buffer is compared, so a write outside `dst` shows.
- On a device that counts calls, `clone()` is one `copy` call, a `contiguous()` that returns `self` is no kernel call, and neither reads or writes single elements.
- Tensors have at most 4 axes and a few hundred elements.
- No NumPy and no PyTorch in your file.

## Why this matters

In PyTorch, `x.transpose(1, 2)` is free and `x.transpose(1, 2).contiguous()` is a full copy of the tensor. Code written as `x.transpose(1, 2).contiguous().view(B, T, -1)` pays that copy because `view` needs strides that the transposed layout cannot give, which the lesson on `view` makes exact. `contiguous()` returning the tensor itself when there is nothing to do is what makes it cheap to call defensively.

The copy kernel is the pattern of every kernel that follows. An elementwise operator is the same loop with two sources and a function applied between the read and the write, and `to(dtype)` is this very kernel with buffers of two dtypes.
