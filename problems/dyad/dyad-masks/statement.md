After this lesson your library selects by a mask: `dd.where(condition, input, other)` takes each element from one of two operands, `masked_fill` overwrites the elements a mask marks, and `nonzero` lists the indices of the elements that are not zero. You write one kernel, the last of the elementwise family. This lesson is in the computing group.

## What is already in your file

- The path of a binary operator, from the lesson on elementwise kernels: `result_type`, `to`, `dd.tensor(value, dtype=..., device=...)`, `_common_device`, `broadcast_tensors`, `zeros`, and `_operand()`.
- The docstring of the kernel `where(dst, condition, a, b)` in `Device`, and `strided_positions`.
- The comparisons of the previous lesson, which make bool tensors.
- `Storage(device, dtype, values=flat)`, which uploads a flat list, and `Storage.tolist()`, which downloads the whole buffer in one device call.

Search the file for the comment line `# ---- dyad-masks ----`: the stubs sit under it in three places.

## Mental model

**`where` is a kernel with three inputs.** The front end is the one you wrote for `+`, with one more operand. `input` and `other` are cast to `result_type(input, other)`. The condition takes no part in promotion: it stays bool. All three are broadcast to one shape, the result is allocated, and the kernel walks four records side by side. At each step it reads the condition's cell and copies one cell, from `a` or from `b`.

It selects and never computes. An `inf` or a nan in the element that is not taken has no effect on the result, which a formula like $c \cdot a + (1 - c) \cdot b$ cannot say of itself: $0 \cdot \infty$ is nan.

**`masked_fill` is `where` with a broadcast number.** The value becomes a 0-d tensor with the dtype of `self`, so the result keeps that dtype, and broadcasting gives it stride 0.

**`nonzero` is the first operation whose shape depends on the values.** Every result so far could be allocated from the records of the operands alone. Here the number of rows is the number of nonzero elements, which no record knows. A kernel writes into a destination that already exists, so this cannot be one kernel call: the front end brings the elements to the host, builds the rows there, and uploads them as a new tensor.

![The nonzero cells of `z`, read in row-major order, are the rows of `z.nonzero()`.](assets/nonzero-rows.svg)

> [!CHECK For the `z` of Figure 1, what is `z.mT.nonzero()`?]
> `[[0, 1], [2, 0], [2, 1]]`. The rows are indices of the tensor `nonzero` was called on, in that tensor's own row-major order. `z.mT` is `[[0.0, 1.5], [-0.0, 0.0], [nan, -2.0]]` over the same six cells, and its nonzero elements in order are `(0, 1)`, `(2, 0)`, `(2, 1)`. Walking the storage instead gives the rows of `z` again.

## Specification

### `where`

```python
class PythonDevice(Device):
    def where(self, dst, condition, a, b): ...

def where(condition, input, other): ...
```

**The kernel** sets element `i` of `dst` to element `i` of `a` where element `i` of `condition` is true, and to element `i` of `b` elsewhere. The four views have one shape, and each is walked by its own offset and strides. Only the cells that `dst` covers change, and the kernel returns `None`.

**`dd.where`** returns a new contiguous tensor with the broadcast shape of the three operands and the dtype `result_type(input, other)`, on their device.

- `condition` is a tensor. Any dtype but bool raises `RuntimeError`.
- `input` and `other` are tensors or Python bools, ints, and floats, in any combination. Anything else raises `TypeError`, as in `result_type`. A number that the given `_check_number(number, dtype)` refuses for the result type raises as it does there.
- Shapes that do not broadcast raise `RuntimeError`, and so do tensors on two devices, the condition included.

PyTorch also has `where(condition)` with one argument, which is `nonzero` returned as a tuple. `dyad` has only the form with three.

### `masked_fill` and `nonzero`

```python
class Tensor:
    def masked_fill(self, mask, value): ...
    def nonzero(self): ...
```

**`masked_fill(mask, value)`** returns a new tensor with `value` where `mask` is true and the elements of `self` elsewhere. `self` does not change, and the result is never `self`.

- `mask` is a tensor. Any dtype but bool raises `RuntimeError`. It is broadcast with `self`, the result has the broadcast shape, and shapes that do not broadcast raise `RuntimeError`.
- `value` is a Python number or a 0-d tensor. A tensor with one or more axes raises `RuntimeError`, also when it has one element: the value is never broadcast. It is cast to the dtype of `self`, which is the dtype of the result: `2.7` fills an int64 tensor with `2`. A number that `_check_number(value, self.dtype)` refuses raises as it does there: a nan into int64 is a `RuntimeError`, as in PyTorch.

**`nonzero()`** returns an int64 tensor of shape `(count, ndim)`. Row `r` holds the index of the `r`-th nonzero element of `self` in row-major order. A nan is nonzero and `-0.0` is zero. For a 0-d tensor the shape is `(1, 0)` or `(0, 0)`. The result is a new contiguous tensor on the device of `self`. PyTorch gives its result the strides `(1, count)`. `dyad` lays it out in row-major order, like every new tensor.

## Example

```python
c = dd.tensor([[True, False, True], [False, False, True]])
x = dd.tensor([[1, 2, 3], [4, 5, 6]])
y = dd.tensor([0.5, 1.5, 2.5])
dd.where(c, x, y)        # [[1.0, 1.5, 3.0], [0.5, 1.5, 6.0]], float32
```

`result_type(x, y)` is float32, so `x` is cast and `y` is not. Broadcast to `(2, 3)`, `c` and the cast `x` keep the strides `(3, 1)` and `y` gets `(0, 1)`. The kernel's walk reads the positions `0, 1, 2, 0, 1, 2` of `y` and takes the second, fourth, and fifth of them.

| expression | dtype | result |
|---|---|---|
| `dd.where(c, x, 2.5)` | float32 | `[[1.0, 2.5, 3.0], [2.5, 2.5, 6.0]]` |
| `dd.where(c, float("inf"), 0.0)` | float32 | `[[inf, 0.0, inf], [0.0, 0.0, inf]]` |
| `x.masked_fill(c, -1.5)` | int64 | `[[-1, 2, -1], [4, 5, -1]]` |
| `y.masked_fill(c, 9)` | float32 | `[[9.0, 1.5, 9.0], [0.5, 1.5, 9.0]]` |
| `c.nonzero()` | int64 | `[[0, 0], [0, 2], [1, 2]]` |
| `dd.tensor(5).nonzero()` | int64 | shape `(1, 0)` |
| `dd.where(c, 1, 0)` | ? | ? |
| `(x > 9).nonzero()` | int64 | shape ? |

## Constraints

- Results are compared with PyTorch 2.15 on shape, dtype, and values, exactly, on strided and broadcast operands of every dtype. The kernel is also called directly with records that have strides of 0 and offsets.
- On a device that counts calls, `where` is one `where` kernel call, plus one `copy` for each of `input` and `other` that is cast. `masked_fill` with a Python number is one `where` call and no other kernel. `nonzero` reads no element with the device's `read`: the elements reach the host in exactly one `download`. The tests also run on a device with opaque buffers.
- A fill value is one that the dtype of `self` can hold.
- No NumPy and no PyTorch in your file.

## Why this matters

Attention hides future tokens with `scores.masked_fill(mask, float("-inf"))` before the softmax, and a loss skips padding with `where`. Both depend on selection being exact: the `-inf` must land only where the mask says, and whatever stood there before, nan included, must be gone.

`nonzero` shows the price of a shape that depends on data. PyTorch's documentation notes that on CUDA it "causes host-device synchronization": the count has to come back before the result can be allocated, and work that would otherwise be queued has to wait for it. Code on hot paths therefore keeps the mask and uses `where`, whose shape is known in advance.
