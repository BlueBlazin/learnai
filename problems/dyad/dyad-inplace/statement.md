After this lesson your library changes tensors in place: `x.add_(y)`, `x += y`, `x.fill_(0)`, `x.copy_(y)`, and `x[1:, ::2] = y`. An in-place operation allocates no result: it writes through a record into cells that other tensors may read. This lesson is in the computing group.

## What is already in your file

- The steps of `_binary_op`: `result_type`, `to`, `dd.tensor(value, dtype=..., device=...)`, `_common_device`, `broadcast_shapes`, `expand`, and `_operand()`.
- The kernels `binary(op, dst, a, b)`, `fill(dst, value)`, and `copy(dst, src)`, which casts to the dtype of `dst`.
- The two overlap checks of the previous lesson.
- `__setitem__` from the lesson Writing Through a View, with two lines `raise NotImplementedError` for this lesson, and the storage's `_version`.

Six wrappers are given: `sub_`, `mul_`, and `div_` call `_inplace_op` as your `add_` does, and `__isub__`, `__imul__`, and `__itruediv__` call those.

## Mental model

**The destination is the left operand.** `x + y` allocates a tensor and hands the `binary` kernel three records. `x.add_(y)` hands it the record of `x` twice, as `dst` and as `a`. At each step the kernel reads `a[i]` and `b[i]` and then writes `dst[i]`, so writing into the cell just read is safe.

**Only the cells of `x` change.** Its dtype, shape, and identity stay, and each has a consequence.

- **Dtype.** A result of the type `result_type(x, y)` must go into cells of the dtype of `x`. PyTorch allows that when the result type's category (bool, then integer, then float) is not higher than that of `x`. A float32 tensor takes a float64 operand. An int64 tensor refuses a float, and refuses every `div_`, because division gives a float.
- **Shape.** `y` is broadcast to the shape of `x`. `x` is never broadcast: the broadcast shape of the two must be the shape of `x`.
- **Identity.** `add_` returns `x` itself. For `x += y` Python calls `x.__iadd__(y)` and binds the name `x` to whatever comes back. A class without `__iadd__` gets `x = x + y`: a new tensor under the old name, while every view of the old one keeps the old values.

**The cells are shared.** A view made before the write reads the new values. The storage's `_version` goes up by 1 for each operation, not for each element, through whichever tensor the write went.

**The two checks come first.** The output must have no internal overlap, and no input may partly overlap it. `fill_` is exempt: it has no input, and storing one value twice in a cell does no harm.

> [!CHECK `x = dd.tensor([1, 2, 3])` is int64. Which of `x.add_(True)`, `x.mul_(2.0)`, `x.div_(1)`, and `x.copy_(dd.tensor([1.5, 2.5, 3.5]))` raise?]
> `x.mul_(2.0)` and `x.div_(1)`. A float result does not go into int64 cells, and `div` of two integers computes in float32. `True` is of a lower category, so `add_(True)` gives `[2, 3, 4]`. `copy_` has no result type: it casts, as `to(dtype)` does, and leaves `[1, 2, 3]`.

## Specification

```python
def _inplace_op(op, t, other): ...

class Tensor:
    def add_(self, other): ...
    def __iadd__(self, other): ...
    def fill_(self, value): ...
    def zero_(self): ...
    def copy_(self, src): ...
    def __setitem__(self, index, value): ...    # two lines change
```

A function here that raises does so before anything is written, and leaves `_version` as it was.

### `_inplace_op(op, t, other)`

Keep the name and the signature: the given wrappers call it. `op` is `"add"`, `"sub"`, `"mul"`, or `"div"`. `other` is a tensor or a Python bool, int, or float. Anything else raises `TypeError`, as in `result_type`.

It raises `RuntimeError` when:

- the result type has a higher category than the dtype of `t`. The result type is `result_type(t, other)`, or float32 for `div` when that is not floating point.
- `op` is `"sub"` and `t`, a tensor `other`, or a Python `other` is bool.
- `other` is a tensor on another device, or `broadcast_shapes(t.shape, other.shape)` is not `t.shape`.
- `_check_no_partial_overlap(t, other)` refuses a tensor `other`, or `_check_no_internal_overlap(t)` refuses `t`.

Otherwise `other` is cast to the dtype of `t` and broadcast to its shape, and one call of the `binary` kernel with the record of `t` as `dst` and as `a` writes the result. `add` on a bool `t` runs the kernel operation `logical_or`. Then the storage's `_version` goes up by 1, and the function returns `t` itself.

PyTorch computes in the result type and casts the result. `dyad` casts `other` first, because its kernel stores straight into cells of the dtype of `t`. The two can differ in the last bit when `t` is float32 and `other` is float64.

### `add_` and `__iadd__`

`add_(other)` is `_inplace_op("add", self, other)`. `__iadd__(other)` returns what `add_` returns.

### `fill_`, `zero_`, `copy_`

**`fill_(value)`** sets every element to `value`, cast to the dtype of `self`, in one call of the `fill` kernel. `value` is a Python bool, int, or float, or a 0-d tensor, whose element is used. A tensor with one or more axes raises `RuntimeError`. No overlap check is made. `_version` goes up by 1 and `self` is returned. **`zero_()`** is `fill_(0)`.

**`copy_(src)`** copies the tensor `src` into `self` in one call of the `copy` kernel: `src` is broadcast to the shape of `self`, and the kernel casts from any dtype to any dtype. It raises `RuntimeError` when `src` does not broadcast to that shape, when the two are on different devices, and when either overlap check refuses. `_version` goes up by 1 and `self` is returned.

### `__setitem__`

Assigning to a slice is a view and a write. Replace the two lines that raise `NotImplementedError` for this lesson. With `target = self[index]`:

- A tensor `value` is copied: `target.copy_(value)`, whatever the number of axes of `target`.
- A number, when `target` has one or more axes, fills it: `target.fill_(value)`.

A number into a 0-d view stays the single write you have. An index with a list or a tensor still raises `NotImplementedError`, until the lesson Writing with Index Tensors. The tests accept that or PyTorch's result, because they are rerun on your later files. PyTorch drops leading axes of size 1 from `value` before it copies. `dyad` does not, so that `x[index] = value` is exactly `x[index].copy_(value)`, and a `value` with more axes than the view raises `RuntimeError`.

## Example

```python
x = dd.arange(12.0).view(3, 4)
col = x[:, 1]                          # cells 1, 5, 9
row = dd.tensor([10, 20, 30, 40])      # int64
x[1:].add_(row)
```

1. **The destination.** `x[1:]` is the record (offset 4, shape `(2, 4)`, strides `(4, 1)`).
2. **Dtype.** `result_type` of a float32 and an int64 tensor is float32, which is the destination's category.
3. **Shape.** `(2, 4)` with `(4,)` broadcasts to `(2, 4)`, which is the destination's shape.
4. **Overlap.** `row` is over another storage, and the destination has no stride of 0.
5. **The operand.** `row` is cast to float32 by one `copy` and expanded to `(2, 4)` with strides `(0, 1)`.
6. **The kernel.** One `binary` call with the destination as `dst` and `a` writes cells 4 to 11, and the storage's `_version` becomes 1.

Rows 1 and 2 of `x` are now `[14, 25, 36, 47]` and `[18, 29, 40, 51]` as floats, and `col.tolist()` is `[1.0, 25.0, 29.0]`. Continuing:

| statement | effect | `x._version` |
|---|---|---|
| `x += 1` | `x` is the same object, `col` is `[2.0, 26.0, 30.0]` | 2 |
| `x[0] = 7` | row 0 is `[7.0, 7.0, 7.0, 7.0]` | 3 |
| `x[:, ::3] = dd.tensor([[1.5], [2.5], [3.5]])` | columns 0 and 3 are `[1.5, 2.5, 3.5]` | 4 |
| `col.fill_(0)` | column 1 of `x` is `[0.0, 0.0, 0.0]` | 5 |
| `x[1:].add_(x[:-1])` | `RuntimeError`, nothing changes | 5 |
| `x[0].expand(2, 4).mul_(2)` | ? | ? |
| `x[0].expand(2, 4).fill_(1)` | ? | ? |

## Constraints

- After each operation the base and its views are compared with PyTorch 2.15 on dtype, shape, values, and `_version`, exactly. The one exception is a float32 tensor with a float64 tensor operand, compared within $2 \cdot 10^{-6}$ relative.
- On a device that counts calls, `x.add_(number)` and `x.add_(y)` with `y` of the dtype of `x` are one `binary` call and no other kernel, and a `y` of another dtype adds one `copy`. `fill_` is one `fill`, and `copy_` and `x[index] = tensor` are one `copy`. The tests also run on a device with opaque buffers.
- Where the checks let real overlap through, the values depend on the order of the loop and are not compared.
- Stored values fit the dtype of the destination, and `copy_` gets a tensor. No test writes in place to a tensor with no elements and a stride of 0, which PyTorch allows.
- No NumPy and no PyTorch in your file.

## Why this matters

An optimizer step in PyTorch is an in-place subtraction from each parameter's cells, and gradients are cleared with `zero_()`: a model is updated without a second copy of it. The same operations are where aliasing bites. `x += 1` and `x = x + 1` look alike, and only the first is seen by every view of `x`. The version you raise is what autograd compares before it uses a tensor it saved.
