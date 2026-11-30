After this lesson your library can convert a tensor to another dtype with `to(dtype)` and its four short forms, and `dd.result_type` says which dtype an operation on mixed operands computes in, by PyTorch's promotion rule. This lesson opens the computing group: each operator of the next lessons calls `result_type`, then `to`, then a kernel.

## What is already in your file

The four dtypes have been in the file since the first lesson, as `DType` objects:

| dtype | `typecode` | `itemsize` | `category` |
|---|---|---|---|
| `dd.bool` | `B` | 1 | 0 |
| `dd.int64` | `q` | 8 | 1 |
| `dd.float32` | `f` | 4 | 2 |
| `dd.float64` | `d` | 8 | 2 |

There is one object per dtype, so dtypes are compared with `is`. At module level the name `bool` is the dtype, and Python's own type is `builtins.bool`.

The stubs are five methods at the end of `Tensor`, and `_promote` and `result_type` at the end of the file. `_promote` is a suggested helper that the tests do not call. They use:

- The `copy(dst, src)` kernel of your python device, which casts each element to the dtype of the buffer of `dst`, with `zeros(shape, dtype=..., device=...)` and `Tensor._operand()`.
- `_scalar_dtype(value)`, the dtype of a Python scalar: bool for a `bool`, int64 for an `int`, float32 for a `float`, and `TypeError` for anything else.

Search the file for the comment line `# ---- dyad-dtypes ----`: the stubs sit under it in two places.

## Mental model

**A cast changes the cells.** A storage has one dtype, so a tensor with another dtype needs another storage, and every element is converted on the way:

| into | conversion |
|---|---|
| int64 | a float is truncated toward zero; `True` is 1 |
| bool | anything nonzero is `True`, nan included |
| float32 | rounded to the nearest float32, which has 24 significant bits; beyond its range the result is an infinity |
| float64 | exact from float32; an int64 above $2^{53}$ is rounded |

Your `copy` kernel already does all four when its two buffers differ in dtype.

**Promotion picks a dtype without looking at a value.** The four dtypes form a chain ordered by category first and by item size second. Promoting two dtypes gives the one further along the chain.

![The promotion chain: a dtype further right is wider, and category counts before item size.](assets/promotion-chain.svg)

If that were the whole rule, multiplying a million float32 weights by one float64 number would turn all of them into float64. PyTorch's rule keeps a small operand from widening a large one. The operands fall into three groups:

1. tensors with at least one axis,
2. 0-d tensors,
3. Python scalars.

Each group is promoted on its own, along the chain. Then the groups are combined in that order, and a later group replaces the result only when its **category** is higher. Within a category a later group changes nothing.

> [!CHECK `x` is a float32 tensor of shape `(1000,)`, and `s = dd.tensor(0.5, dtype=dd.float64)` is 0-d. What is `dd.result_type(x, s)`?]
> float32. `s` is in the second group, float64 has the category of float32, and so `s` does not replace it. The answer float64, "the wider type", is the rule inside one group: `dd.result_type(x, s.view(1))` is float64, because `s.view(1)` has an axis and is promoted together with `x`. What decides the group is the number of axes, not the number of elements.

## Specification

```python
class Tensor:
    def to(self, target): ...
    def float(self): ...
    def double(self): ...
    def long(self): ...
    def bool(self): ...

def result_type(*operands): ...
```

### `to(target)`

- **`target` is the dtype of `self`.** Returns `self` itself.
- **`target` is another dtype.** Returns a new tensor with the shape and device of `self` and the dtype `target`. It owns a new storage of exactly `numel()` cells, with offset 0, contiguous strides, and `_base` `None`. The elements are cast as in the table above, by one call of the device's `copy` kernel.
- **`target` is not a `DType`.** That is the device path, `to("python")`, which lesson `dyad-devices` writes. Write it as one line, `raise NotImplementedError`, tested before anything else. That lesson replaces the line.

Two differences from PyTorch:

- PyTorch's `to` keeps the strides of a permuted tensor whose cells form a dense block. `dyad` lays the result out in row-major order, as its `clone()` does, so that one rule covers every new tensor. Shape, dtype, and values are PyTorch's.
- A float that int64 cannot hold (nan, an infinity, or a magnitude of $2^{63}$ or more) raises in `dyad`: the `ValueError` or `OverflowError` of Python's own conversion. PyTorch stores some int64 without an error.

### `float()`, `double()`, `long()`, `bool()`

They return `to(dd.float32)`, `to(dd.float64)`, `to(dd.int64)`, and `to(dd.bool)`.

### `result_type(*operands)`

Returns the dtype, one of the four objects, that an operation on the operands computes in. There is at least one operand, and each is a tensor or a Python `bool`, `int`, or `float`. Anything else raises `TypeError`.

1. Sort the operands into the three groups. The dtype of a Python scalar is `_scalar_dtype` of it.
2. Promote the dtypes inside each group: of two dtypes, take the one with the higher category, and for equal categories the one with the larger item size.
3. Take the result of the first group that has an operand. Go through the later groups in order. A group replaces the result when its category is higher than the result's.

The order of the operands does not matter. No element is read.

## Example

**Casts.** `v = dd.tensor([-1.7, 2.9, 0.0, 0.5], dtype=dd.float64)`.

| expression | result |
|---|---|
| `v.long()` | `[-1, 2, 0, 0]` |
| `v.bool()` | `[True, True, False, True]` |
| `v.float()` | `[-1.7000000476837158, 2.9000000953674316, 0.0, 0.5]` |
| `v.float().double()` | the same four numbers: the lost bits do not come back |
| `v.double() is v` | `True` |

`0.5` survives float32 unchanged because it is a power of two. `-1.7` does not, and `tolist()` shows the float32 value with the digits of a Python float.

**`result_type`, in full.** `b` is a bool tensor of shape `(3,)`, `z = dd.tensor(7)` is a 0-d int64 tensor, and the third operand is the Python float `2.5`.

1. **Groups.** With axes: `b`, bool. 0-d: `z`, int64. Scalars: `2.5`, float32. Each group has one dtype, so nothing is promoted inside a group.
2. **First group.** The result starts as bool, category 0.
3. **0-d group.** int64 has category 1, which is higher. The result is int64.
4. **Scalar group.** float32 has category 2, which is higher. The result is float32.

`dd.result_type(b, z, 2.5)` is `dd.float32`.

**More.** `i` is int64 and `f` is float32, both of shape `(3,)`. `g` is float64 of shape `(1,)`, and `s` is the 0-d float64 tensor of the intuition check.

| operands | result | why |
|---|---|---|
| `f, s` | float32 | same category |
| `f, g` | float64 | one group, larger item size |
| `i, 2.5` | float32 | higher category, and a Python float is float32 |
| `b, 1` | int64 | higher category |
| `i, f` | float32 | category before item size |
| `s, z` | float64 | one group |
| `i, s, True` | ? | |
| `f, s, 1.5` | ? | |

## Constraints

- Casts are compared with PyTorch 2.15 exactly on shape, dtype, and values, on contiguous tensors, views with unusual strides, 0-d tensors, and empty tensors. `result_type` is compared with PyTorch for every pair of operand kinds, and with the rule above for other numbers of operands.
- On a device that counts calls, `to` with another dtype is one `copy` call and reads no single element, and `to` with the same dtype is no call.
- Floats cast to int64 are finite and below $2^{63}$ in magnitude, except in one case that asks only for the error.
- No NumPy and no PyTorch in your file.

## Why this matters

A model's weights are float32, and code around them is full of Python numbers and 0-d tensors: `x * 0.5`, a learning rate, a loss weight computed in double precision. If each of those widened its operand, one stray float64 would double the memory of every tensor it touched and slow every operation after it. The three groups are what lets `x * 0.5` stay float32, while an int64 tensor of token counts times `0.5` still becomes float.

The casts decide what survives. float32 counts exactly only up to $2^{24}$, so `dd.tensor([16777217]).float()` holds 16777216. Truncation toward zero means `long()` is not rounding: `2.9` becomes 2. And the gradient checks later in this course run in float64, because float32 has too few bits for a finite difference.
