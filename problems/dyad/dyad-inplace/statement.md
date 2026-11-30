After this lesson your library changes tensors in place: `x.add_(y)`, `x += y`, `x.fill_(0)`, `x.copy_(y)`, and `x[1:, ::2] = y`. An in-place operation allocates no result: it writes through a record into cells that other tensors may read. This lesson is in the computing group.

## What is already in your file

- `_binary_op` and its steps: `result_type`, `to`, `dd.tensor(value, dtype=..., device=...)`, `_common_device`, `broadcast_shapes`, `expand`, and `_operand()`.
- The kernels `binary(op, dst, a, b)`, `fill(dst, value)`, and `copy(dst, src)`, which casts to the dtype of `dst`.
- The two overlap checks of the previous lesson.
- `__setitem__` from the lesson Writing Through a View, and the storage's `_version`.

Six wrappers are given: `sub_`, `mul_`, and `div_` call `_inplace_op` as your `add_` does, and `__isub__`, `__imul__`, and `__itruediv__` call those.

Search the file for the comment line `# ---- dyad-inplace ----`: the stubs sit under it in two places, and the two lines to replace in `__setitem__` end in `# dyad-inplace`.

## Mental model

**The destination is the left operand.** `x + y` allocates a tensor and hands the `binary` kernel three records. `x.add_(y)` hands it the record of `x` twice, as `dst` and as `a`. At each step the kernel reads `a[i]` and `b[i]` and then writes `dst[i]`, so writing into the cell just read is safe.

**Only the cells of `x` change.** Its dtype, shape, and identity stay, and each has a consequence.

- **Dtype.** A result of the type `result_type(x, y)` must go into cells of the dtype of `x`. PyTorch allows that when the result type's category (bool, then integer, then float) is not higher than that of `x`. A float32 tensor takes a float64 operand. An int64 tensor refuses a float, and refuses every `div_`, because division gives a float.
- **Shape.** `y` is broadcast to the shape of `x`. `x` is never broadcast: the broadcast shape of the two must be the shape of `x`.
- **Identity.** `add_` returns `x` itself. For `x += y` Python calls `x.__iadd__(y)` and binds the name `x` to whatever comes back. A class without `__iadd__` gets `x = x + y`: a new tensor under the old name, while every view of the old one keeps the old values.

**The cells are shared.** A view made before the write reads the new values. The storage's `_version` goes up by 1 for each operation, not for each element, through whichever tensor the write went.

**The two checks come first.** The output must have no internal overlap, and no input may partly overlap it. `fill_` with a number is exempt: it has no input, and storing one value twice in a cell does no harm.

> [!CHECK `x = dd.tensor([1, 2, 3])` is int64. Which of `x.add_(True)`, `x.mul_(2.0)`, `x.div_(1)`, and `x.copy_(dd.tensor([1.5, 2.5, 3.5]))` raise?]
> `x.mul_(2.0)` and `x.div_(1)`. A float result does not go into int64 cells, and `div` of two integers computes in float32. `True` is of a lower category, so `add_(True)` gives `[2, 3, 4]`. `copy_` has no result type: it casts, as `to(dtype)` does, and leaves `[1, 2, 3]`.

## Specification

```python
def _inplace_op(op, t, other): ...
def _copy_to(dst, src): ...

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

Otherwise the result is written in one of two ways, the storage's `_version` goes up by 1, and the function returns `t` itself.

- **The result type is the dtype of `t`.** `other` is cast to it and broadcast to the shape of `t`, and one call of the `binary` kernel with the record of `t` as `dst` and as `a` writes. `add` on a bool `t` runs the kernel operation `logical_or`.
- **The result type is wider**: float64, for a float32 `t` and a float64 tensor with axes. PyTorch computes that result out of place and casts it back. Do the same: one `copy` moves `_binary_op(op, t, other)` into `t`.

`add_(other)` is `_inplace_op("add", self, other)`, and `__iadd__(other)` returns what `add_` returns.

### `fill_`, `zero_`, `copy_`

**`fill_(value)`** sets every element to `value`, cast to the dtype of `self`, in one call of the `fill` kernel. `value` is a Python bool, int, or float, or a 0-d tensor, whose element is used. A tensor with one or more axes raises `RuntimeError`. A number that the given `_check_number(value, self.dtype)` refuses raises as it does there. A tensor's element that int64 cannot hold raises too, where PyTorch stores an unspecified integer. A number is stored with no overlap check. With a tensor, PyTorch's `fill_` is a `copy_`, so `_check_no_internal_overlap(self)` is made first. `_version` goes up by 1 and `self` is returned. **`zero_()`** is `fill_(0)`.

**`copy_(src)`** copies the tensor `src` into `self` in one call of the `copy` kernel: `src` is broadcast to the shape of `self`, and the kernel casts from any dtype to any dtype. It raises `RuntimeError` when `src` does not broadcast to that shape, when the two are on different devices, and when either overlap check refuses. The checks get `src` as it was passed, before it is broadcast. `_version` goes up by 1 and `self` is returned.

### Assignment

Replace the two lines of `__setitem__` that raise `NotImplementedError` for this lesson. With `target = self[index]`, a tensor `value` goes to `_copy_to(target, value)`, and a number fills a `target` that has one or more axes: `target.fill_(value)`. A number into a 0-d view stays the single write you have.

**`_copy_to(dst, src)`** is PyTorch's assignment of a tensor, which accepts more than `copy_` does:

1. With equal shapes it is `dst.copy_(src)`.
2. Otherwise a 0-d `src` fills: `dst.fill_(src)`.
3. Otherwise every leading axis of size 1 is dropped from `src`, the rest is expanded to the shape of `dst`, and `dst.copy_` gets that view.

In step 3 the overlap check sees a stretched view, which is not dense and so too hard to decide: `x[:] = x[0]` is allowed where `x.copy_(x[0])` is refused.

An index with a list or a tensor still raises `NotImplementedError`, until the lesson Writing with Index Tensors. The tests accept that or PyTorch's result, because they are rerun on your later files.

## Example

```python
x = dd.arange(12.0).view(3, 4)
col = x[:, 1]                          # cells 1, 5, 9
row = dd.tensor([10, 20, 30, 40])      # int64
x[1:].add_(row)
```

`x[1:]` is the record (offset 4, shape `(2, 4)`, strides `(4, 1)`). The result type is float32 and the broadcast shape is `(2, 4)`, so nothing refuses. `row` is cast to float32 by one `copy` and expanded with strides `(0, 1)`, one `binary` call writes cells 4 to 11, and `_version` becomes 1.

Rows 1 and 2 of `x` are now `[14, 25, 36, 47]` and `[18, 29, 40, 51]` as floats, and `col.tolist()` is `[1.0, 25.0, 29.0]`. Continuing:

| statement | effect | `x._version` |
|---|---|---|
| `x += 1` | `x` is the same object, `col` is `[2.0, 26.0, 30.0]` | 2 |
| `x[0] = 7` | row 0 is `[7.0, 7.0, 7.0, 7.0]` | 3 |
| `x[:, ::3] = dd.tensor([[1.5], [2.5], [3.5]])` | columns 0 and 3 are `[1.5, 2.5, 3.5]` | 4 |
| `col.fill_(0)` | column 1 of `x` is `[0.0, 0.0, 0.0]` | 5 |
| `x[1:].add_(x[:-1])` | `RuntimeError`, nothing changes | 5 |
| `x.copy_(x[0])` | `RuntimeError`, nothing changes | 5 |
| `x[:] = x[0]` | every row is `[1.5, 0.0, 7.0, 1.5]` | 6 |
| `x[0].expand(2, 4).mul_(2)` | ? | ? |
| `x[0].expand(2, 4).fill_(1)` | ? | ? |

## Constraints

- After each operation the base and its views are compared with PyTorch 2.15 on dtype, shape, values, and `_version`, exactly.
- On a device that counts calls, `x.add_(number)` and `x.add_(y)` with `y` of the dtype of `x` are one `binary` call and no other kernel, and a `y` of another dtype adds one `copy`. A float64 `y` into a float32 `x` is two `copy` calls and one `binary`. `fill_` with a number is one `fill`, and `copy_` and `x[index] = tensor` are one `copy`. The tests also run on a device with opaque buffers.
- Where the checks let real overlap through and the result depends on the order of the loop, the values are not compared.
- Stored values fit the dtype of the destination, and `copy_` gets a tensor.
- No NumPy and no PyTorch in your file.

## Why this matters

An optimizer step in PyTorch is an in-place subtraction from each parameter's cells, and gradients are cleared with `zero_()`. The version you raise is what autograd compares before it uses a tensor it saved.
