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

1. **Promote.** `result_type(a, b)` gives the computing dtype. Cast each tensor with `to` (free if already matching). A Python number becomes a 0-d tensor via `dd.tensor` (an upload, no kernel).
2. **Broadcast.** `broadcast_tensors` turns operands into equal-shape views; stretched axes have stride 0 and copy nothing.
3. **Allocate.** Allocate a new contiguous result tensor of that shape.
4. **Hand over.** Pass three `View` records (result and operands) to the device.
5. **Walk.** Walk the three records side by side with `strided_positions`. Because all three share one shape, step `k` visits the same index in each: read one cell per operand, apply the function, and write one cell.

The kernel knows nothing about broadcasting or dtypes: a stride-0 axis simply revisits its cell.

![The storages of `a`, `b`, and the result of `a * b`: under each cell, the steps of the kernel's walk that visit it.](assets/three-walks.svg)

> [!CHECK At step 4 of Figure 1 the kernel writes storage position 3 of the result. Which storage positions of `a` and `b` does it read?]
> Position 4 of `a` and position 1 of `b`. Result position 3 is index `(1, 1)`: $1 \cdot 1 + 1 \cdot 3 = 4$ in `a` and $1 \cdot 0 + 1 \cdot 1 = 1$ in `b`. "3 and 3" assumes one counter shared across buffers, which only works when all three are contiguous with offset 0.

## Specification

### The kernels

```python
class PythonDevice(Device):
    def unary(self, op, dst, src): ...
    def binary(self, op, dst, a, b): ...
```

`unary` sets `dst[i] = UNARY_FUNCTIONS[op](src[i])`; `binary` sets `dst[i] = BINARY_FUNCTIONS[op](a[i], b[i])`. All views share one shape and are walked by their own offset and strides. Only cells covered by `dst` change, the kernel returns `None`, and `dst` may alias `a` or `src`.

Int64 overflow wraps around, as in C and PyTorch: when the buffer raises `OverflowError`, store `_wrap_int64(value)`. `dd.tensor([2**62]) * 4` is `[0]`.

### The front end

```python
def _unary_op(op, t, floating=False): ...
def _binary_op(op, a, b): ...
```

Both return a new contiguous tensor owning a storage of exactly its elements on the operands' device.

**`_unary_op`** fills the result of `t`'s shape and dtype with one `unary` call. With `floating=True`, a non-floating `t` is cast to float32 first.

**`_binary_op`** takes tensors and Python bools, ints, and floats (at least one tensor) and runs the five steps, checking in this order:

- Any other operand type: return `NotImplemented` (Python tries the other operand and raises `TypeError`).
- `op` in `_COMPARISONS`, and `op` in `_LOGICAL`: one line each, `raise NotImplementedError` (replaced in Comparisons and Logical Operators).
- `"div"` with a non-floating result type computes in float32.
- `"sub"` with a bool operand (`_is_bool`) raises `NotImplementedError` with a message.
- `"pow"` raises `NotImplementedError` with a message when the result type is bool and the exponent is a tensor.
- `"add"` with result type bool runs kernel op `"logical_or"` (a bool cell holds 0 or 1, and `1 + 1` would store 2).

Incompatible shapes or mismatched devices raise `RuntimeError`.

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
