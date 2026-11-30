After this lesson your library computes: `+`, `-`, `*`, `/`, `**`, negation, `exp`, `log`, `sqrt`, `tanh`, `abs`, `maximum`, and `minimum` work on tensors of any shape, layout, and dtype. You write the two kernels behind them and the two front-end functions that call the kernels. This lesson is in the computing group.

## What is already in your file

From earlier lessons: `result_type` and `to(dtype)`, `broadcast_tensors`, `zeros(shape, dtype=..., device=...)`, `dd.tensor(value, dtype=..., device=...)`, `Tensor._operand()`, and `strided_positions(view)`.

New and complete in the starter:

- **`UNARY_FUNCTIONS` and `BINARY_FUNCTIONS`**, above `PythonDevice`, map the name of a kernel operation (`"add"`, `"div"`, `"exp"`) to the Python function of one or two elements. Where Python would raise, they return what IEEE arithmetic returns: `1 / 0` is `inf` and `log(-1)` is nan. Read the docstrings of `unary` and `binary` in `Device` now.
- **`_wrap_int64(value)`** returns `value` modulo $2^{64}$, taken from the signed range.
- **`_common_device(*tensors)`** returns the device all the tensors are on and raises `RuntimeError` for two devices. **`_is_bool(operand)`** is true for a bool tensor and a Python `bool`. `_COMPARISONS` and `_LOGICAL` are tuples of operation names.
- **One-line wrappers**: `__radd__`, `__mul__`, `__rmul__`, `__truediv__`, `__rtruediv__`, `__rpow__`, `abs`, `log`, `sqrt`, `tanh`, `maximum`, `minimum`, and `dd.maximum` and `dd.minimum`. Each forwards to `_binary_op(op, a, b)` or `_unary_op(op, t, floating=False)`, which you write, so those two signatures are fixed.

Search the file for the comment line `# ---- dyad-elementwise ----`: the stubs sit under it in three places.

## Mental model

`a * b` takes five steps. Only the last one touches a cell.

1. **Promote.** `result_type(a, b)` is the dtype the operation computes in. Each tensor is cast to it with `to`, which costs nothing when the dtype is already right. A Python number becomes a 0-d tensor of that dtype with `dd.tensor`, which is an upload and no kernel.
2. **Broadcast.** `broadcast_tensors` turns the operands into views of one shape. A stretched axis has stride 0, and nothing is copied.
3. **Allocate.** The result is a new contiguous tensor of that shape.
4. **Hand over.** The device gets three `View` records: the result and the two operands.
5. **Walk.** The kernel walks the three records side by side with `strided_positions`. They have one shape, so the `k`-th position of each walk belongs to the same index. Each step reads one cell per operand, applies the function, and writes one cell.

The kernel knows nothing about broadcasting or dtypes. A broadcast operand is a record with a stride of 0, and the walk reads its cell again.

![The storages of `a`, `b`, and the result of `a * b`: under each cell, the steps of the kernel's walk that visit it.](assets/three-walks.svg)

> [!CHECK At step 4 of Figure 1 the kernel writes storage position 3 of the result. Which storage positions of `a` and `b` does it read?]
> Position 4 of `a` and position 1 of `b`. Position 3 of the result is index `(1, 1)`. In `a` that index is $1 \cdot 1 + 1 \cdot 3 = 4$, and in `b` it is $1 \cdot 0 + 1 \cdot 1 = 1$. The answer "3 and 3" is one counter shared by three buffers. It is right only when all three records are contiguous with offset 0.

## Specification

### The kernels

```python
class PythonDevice(Device):
    def unary(self, op, dst, src): ...
    def binary(self, op, dst, a, b): ...
```

`unary` sets element `i` of `dst` to `UNARY_FUNCTIONS[op]` of element `i` of `src`. `binary` sets it to `BINARY_FUNCTIONS[op]` of the elements `i` of `a` and `b`. The views of one call have one shape, and each is walked by its own offset and strides. Only the cells that `dst` covers change, and a kernel returns `None`. `dst` may be the same view as `a` or `src`.

An int64 result that int64 cannot hold wraps around, as in C and in PyTorch: when the buffer refuses a value with `OverflowError`, the kernel stores `_wrap_int64(value)`. `dd.tensor([2**62]) * 4` is `[0]`.

### The front end

```python
def _unary_op(op, t, floating=False): ...
def _binary_op(op, a, b): ...
```

Both return a new contiguous tensor that owns a storage of exactly its elements, on the device of the operands.

**`_unary_op`** returns the tensor of the shape and dtype of `t` that one `unary` call fills. With `floating=True`, a `t` that is not floating point is cast to float32 first.

**`_binary_op`** takes tensors and Python bools, ints, and floats, at least one tensor, and runs the five steps. Its rules, tested in this order:

- An operand of any other type: return `NotImplemented`. Python then tries the other operand and raises `TypeError`.
- `op` in `_COMPARISONS`, and `op` in `_LOGICAL`: one line each, `raise NotImplementedError`. The next lesson, Comparisons and Logical Operators, replaces these two lines.
- `"div"` with a result type that is not floating point computes in float32.
- `"sub"` with a bool operand (`_is_bool`) raises `NotImplementedError` with a message.
- `"pow"` raises `NotImplementedError` with a message when the result type is bool and the exponent is a tensor.
- `"add"` with the result type bool runs the kernel operation `"logical_or"`. A bool cell holds 0 or 1, and `1 + 1` would store 2.

Shapes that do not broadcast raise `RuntimeError`, and so do tensors on two devices.

### Six methods

```python
class Tensor:
    def __add__(self, other): ...      # "add"
    def __sub__(self, other): ...      # "sub"
    def __rsub__(self, other): ...     # other - self
    def __pow__(self, exponent): ...   # "pow"
    def __neg__(self): ...             # "neg"
    def exp(self): ...                 # "exp", floating
```

`__pow__` raises `RuntimeError` for a negative Python `int` exponent when `self` is not floating point. `__neg__` raises `NotImplementedError` with a message for a bool tensor.

### Differences from PyTorch

- PyTorch's result keeps the axis order of a permuted operand in its strides. `dyad` lays every new tensor out in row-major order.
- None for bools: PyTorch raises `NotImplementedError` with a message too. The tests accept any `RuntimeError`, which it is. With no message it is a stub to the judge.

## Example

```python
x = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y = dd.tensor([10, 100])
a = x.mT                  # shape (3, 2), strides (1, 3), over the storage of x
a * y
```

1. **Promote** to float32. `a.to(float32)` is `a` itself, and `y.to(float32)` is a new tensor with the cells `10.0, 100.0`.
2. **Broadcast** to `(3, 2)`. `a` keeps the strides `(1, 3)`, and the other operand gets `(0, 1)` over its two cells.
3. **Allocate** six float32 cells, strides `(2, 1)`.
4. **Hand over** three records with offset 0 and shape `(3, 2)`.
5. **Walk**, as in Figure 1. The three middle columns are storage positions:

| index | result | `a` | `b` | written |
|---|---|---|---|---|
| `(0, 0)` | 0 | 0 | 0 | $1 \cdot 10$ |
| `(0, 1)` | 1 | 3 | 1 | $4 \cdot 100$ |
| `(1, 0)` | 2 | 1 | 0 | $2 \cdot 10$ |
| `(1, 1)` | 3 | 4 | 1 | $5 \cdot 100$ |
| `(2, 0)` | 4 | 2 | 0 | $3 \cdot 10$ |
| `(2, 1)` | 5 | 5 | 1 | $6 \cdot 100$ |

The result is `[[10., 400.], [20., 500.], [30., 600.]]`, float32.

More, with `i = dd.tensor([7, -7, 2])`:

| expression | dtype | result |
|---|---|---|
| `i / 2` | float32 | `[3.5, -3.5, 1.0]` |
| `2 - i` | int64 | `[-5, 9, 0]` |
| `2 ** i` | int64 | `[128, 0, 4]` |
| `i ** -1` | | `RuntimeError` |
| `i / 0` | float32 | `[inf, -inf, inf]` |
| `i.log()` | float32 | `[1.9459, nan, 0.6931]` |

## Constraints

- Results are compared with PyTorch 2.15 on shape, dtype, and values. Integer and bool results are exact. So are float results of `+`, `-`, `*`, `/`, `sqrt`, negation, `abs`, `maximum`, and `minimum`: a double result stored as float32 is the correctly rounded float32 result. `exp`, `log`, `tanh`, `**`, and a number divided by a tensor (PyTorch multiplies by a reciprocal there) are within a relative $2 \cdot 10^{-6}$ in float32 and $10^{-12}$ in float64.
- On a device that counts calls, an operator is one `binary` or `unary` call, plus one `copy` for each tensor whose dtype is not the computing dtype. No other kernel runs and no single element is read or written. The tests also run on a device with opaque buffers.
- The kernels are also called directly, with records that have strides of 0, offsets, sizes of 1 and 0, and no axes.
- The given `maximum` and `minimum` raise `TypeError` for a number.
- No NumPy and no PyTorch in your file.

## Why this matters

Every arithmetic line of a model runs this path. PyTorch builds one iterator per call: it broadcasts, promotes, computes strides per operand, allocates the output, and hands the kernel a pointer and a stride per operand. The bookkeeping happens once, outside the loop, so `x.mT + bias` costs neither a transposed copy of `x` nor a full-size copy of `bias`.
