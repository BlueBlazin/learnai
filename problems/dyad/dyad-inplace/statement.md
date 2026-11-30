After this lesson your library changes tensors in place: `x.add_(y)`, `x += y`, `x.fill_(0)`, `x.copy_(y)`, and `x[1:, ::2] = y`. An in-place operation allocates no result: it writes through a record into cells that other tensors may read. This lesson is in the computing group.

## What is already in your file

- `_binary_op` and its steps: `result_type`, `to`, `dd.tensor(value, dtype=..., device=...)`, `_common_device`, `broadcast_shapes`, `expand`, and `_operand()`.
- The kernels `binary(op, dst, a, b)`, `fill(dst, value)`, and `copy(dst, src)`, which casts to the dtype of `dst`.
- The two overlap checks of the previous lesson.
- `__setitem__` from the lesson Writing Through a View, and the storage's `_version`.

Six wrappers are given: `sub_`, `mul_`, and `div_` call `_inplace_op` as your `add_` does, and `__isub__`, `__imul__`, and `__itruediv__` call those.

Search the file for the comment line `# ---- dyad-inplace ----`: the stubs sit under it in two places, and the two lines to replace in `__setitem__` end in `# dyad-inplace`.

## Mental model

**The destination is the left operand.** `x + y` allocates a tensor and passes three records to `binary`. `x.add_(y)` passes `x`'s record twice, as `dst` and `a`. Each step reads `a[i]` and `b[i]` before writing `dst[i]`, so writing into the cell just read is safe.

**Only `x`'s cells change.** Its dtype, shape, and identity stay fixed:

- **Dtype.** `result_type(x, y)` must fit in `x`'s dtype category (bool, integer, float): `result_type`'s category cannot exceed `x`'s. A float32 tensor accepts float64; an int64 tensor rejects floats and all `div_` calls (division produces float).
- **Shape.** `y` broadcasts to `x.shape`; `x` never broadcasts (`broadcast_shapes(x.shape, y.shape)` must equal `x.shape`).
- **Identity.** `add_` returns `x` itself. For `x += y`, Python calls `x.__iadd__(y)` and rebinds `x` to the return value. Without `__iadd__`, `x = x + y` creates a new tensor while existing views keep the old values.

**Shared cells.** Views made before the write see the new values. The storage's `_version` increments by 1 per operation (not per element), regardless of which view ran the write.

**Overlap checks come first.** The destination cannot have internal overlap, and no input may partly overlap it. `fill_` with a number is exempt: it has no tensor input, and writing one value twice to a cell is harmless.

> [!CHECK `x = dd.tensor([1, 2, 3])` is int64. Which of `x.add_(True)`, `x.mul_(2.0)`, `x.div_(1)`, and `x.copy_(dd.tensor([1.5, 2.5, 3.5]))` raise?]
> `x.mul_(2.0)` and `x.div_(1)`: floats do not fit in int64, and `div` of integers computes in float32. `True` has a lower category (`add_(True)` gives `[2, 3, 4]`), and `copy_` casts like `to(dtype)` (leaving `[1, 2, 3]`).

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

Any function that raises must do so before writing anything or changing `_version`.

### `_inplace_op(op, t, other)`

Keep the name and signature: given wrappers call it. `op` is `"add"`, `"sub"`, `"mul"`, or `"div"`. `other` is a tensor or Python bool, int, or float; anything else raises `TypeError`, as in `result_type`.

Raises `RuntimeError` when:

- the result type (`result_type(t, other)`, or float32 for non-floating `div`) has a higher category than `t.dtype`;
- `op` is `"sub"` and either operand is bool (tensor or Python `bool`);
- `other` is a tensor on another device, or `broadcast_shapes(t.shape, other.shape) != t.shape`;
- `_check_no_partial_overlap(t, other)` refuses a tensor `other`, or `_check_no_internal_overlap(t)` refuses `t`.

Otherwise, write the result, increment `_version` by 1, and return `t`:

- **Result type equals `t.dtype`:** cast and broadcast `other` to `t.shape`, then run one `binary` call with `t` as both `dst` and `a` (`"add"` on bool runs `"logical_or"`).
- **Wider result type** (float64 from float32 `t` and a float64 tensor with axes): compute `_binary_op(op, t, other)` out of place and `copy` it back into `t`.

`add_(other)` is `_inplace_op("add", self, other)`, and `__iadd__(other)` returns `add_(other)`.

### `fill_`, `zero_`, `copy_`

**`fill_(value)`** fills every element with `value` cast to `self.dtype` in one `fill` kernel call. `value` is a Python bool, int, or float, or a 0-d tensor; a tensor with axes raises `RuntimeError`. Invalid numbers raise as `_check_number(value, self.dtype)` does (including a 0-d tensor value outside int64 range, where PyTorch stores an unspecified integer). A number skips overlap checks; a 0-d tensor runs `_check_no_internal_overlap(self)` first (PyTorch treats tensor `fill_` as `copy_`). Increments `_version` by 1 and returns `self`. **`zero_()`** is `fill_(0)`.

**`copy_(src)`** broadcasts tensor `src` to `self.shape` and copies (casting any dtype to any dtype) in one `copy` call. Raises `RuntimeError` if shapes do not broadcast, devices differ, or either overlap check refuses (checking `src` before broadcasting). Increments `_version` by 1 and returns `self`.

### Assignment

Replace the two `# dyad-inplace` `NotImplementedError` lines in `__setitem__`. With `target = self[index]`, a tensor `value` calls `_copy_to(target, value)`, and a number fills a non-0-d `target` via `target.fill_(value)` (0-d writes stay single-element).

**`_copy_to(dst, src)`** matches PyTorch's tensor assignment, which accepts more than `copy_`:

1. Equal shapes: `dst.copy_(src)`.
2. Otherwise, 0-d `src`: `dst.fill_(src)`.
3. Otherwise: strip every leading size-1 axis from `src`, expand to `dst.shape`, and pass that view to `dst.copy_`.

In step 3 the overlap check sees a non-dense stretched view and allows it: `x[:] = x[0]` succeeds whereas `x.copy_(x[0])` raises.

List or tensor indices still raise `NotImplementedError` until Writing with Index Tensors (tests accept either `NotImplementedError` or PyTorch's result).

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
