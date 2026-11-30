After this lesson your library multiplies matrices: `a @ b` for vectors, matrices, and batches of matrices that broadcast. You write one kernel, which multiplies a batch of matrices by a batch of matrices, and a front end that turns every other case into that one. This lesson is in the computing group.

## What is already in your file

- The docstring of `matmul(dst, a, b)` in `Device`, the `View` record, and `_wrap_int64`.
- `unsqueeze`, `expand`, `reshape`, `view`, and `dd.broadcast_shapes`.
- `zeros(shape, dtype=..., device=...)`, `_common_device`, and `_operand()`.
- New and complete in the starter: `_check_tensor(value, name)`, which raises `TypeError` unless `value` is a tensor.

Search the file for the comment line `# ---- dyad-matmul ----`: the stubs sit under it in three places.

## Mental model

**The kernel** takes three 3-D views: `a` of shape $(B, n, m)$, `b` of shape $(B, m, p)$, and `dst` of shape $(B, n, p)$. For each batch index $t$:

$$
\text{dst}[t, i, j] = \sum_{k=0}^{m-1} a[t, i, k] \cdot b[t, k, j] .
$$

Because the operands have different shapes, one `strided_positions` walk does not fit. Instead, compute each address directly as the sum walks a row of `a` (last axis) and a column of `b` (middle axis):

$$
\text{row: } o_a + t\,s^a_0 + i\,s^a_1 + k\,s^a_2 \qquad
\text{column: } o_b + t\,s^b_0 + k\,s^b_1 + j\,s^b_2
$$

where $o$ is the offset and $s_0, s_1, s_2$ are the strides, writing to $o_d + t\,s^d_0 + i\,s^d_1 + j\,s^d_2$. None of these walks assumes a layout: a transposed operand has swapped strides, and an expanded batch has stride 0 so every $t$ reads the same matrix.

![For `dst[0, 1, 0]` the kernel reads row 1 of `a` in steps of 1 and column 0 of `b` in steps of 2.](assets/three-walks.svg)

**The front end** reduces every case to one kernel call, avoiding copies whenever a view works:

1. **Promote 1-D operands to matrices:** `unsqueeze(0)` on the left to $(1, m)$, `unsqueeze(-1)` on the right to $(m, 1)$. Only those added axes are dropped from the result shape.
2. **Broadcast batch axes:** the last two axes are the matrix, and all earlier axes are the batch. Broadcast only the batch shapes, then `expand` each operand (copying nothing) to the common batch shape plus its matrix shape.
3. **Fold batch axes into one:** `reshape` each operand to $(B, n, m)$ or $(B, m, p)$, where $B$ is the batch size product (1 if none). `reshape` returns a view when strides allow, copying otherwise.
4. **Allocate the result** in its final shape and pass a $(B, n, p)$ view of it to the kernel.

> [!CHECK `A` is contiguous with shape `(2, 3)` over cells `1, 2, 3, 4, 5, 6`. For `A.mT @ A`, which storage positions hold row 1 of the left operand?]
> Positions 1 and 4 (values 2 and 5). `A.mT` has shape `(3, 2)` and strides `(1, 3)`: row 1 starts at $1 \cdot 1$ and steps by 3. Treating it as contiguous reads positions 2 and 3 (values 3 and 4).

## Specification

```python
class PythonDevice(Device):
    def matmul(self, dst, a, b): ...

def matmul(input, other): ...

class Tensor:
    def matmul(self, other): ...
    def __matmul__(self, other): ...
```

**The kernel `matmul(dst, a, b)`** sets every element of `dst` by the formula above. The three views have the shapes $(B, n, m)$, $(B, m, p)$, and $(B, n, p)$, one dtype, and no cell of `dst` is a cell of `a` or `b`.

- Each view is read through its own offset and strides. Any stride may be 0.
- It sets `dst`: what the cells held before does not matter. With $m = 0$ the sum has no terms and every element of `dst` becomes 0.
- Only the cells that `dst` covers change, and the kernel returns `None`.
- An int64 sum that int64 cannot hold wraps around: the kernel stores `_wrap_int64` of it.

**`dd.matmul(input, other)`** returns the product of two tensors with at least one axis each.

- The result has the broadcast batch shape, then $n$ unless `input` is 1-D, then $p$ unless `other` is 1-D. Two 1-D operands give a 0-d tensor.
- It is a new contiguous tensor that owns its storage (`_base` is `None`), with the dtype of the operands, on their device.
- There is no promotion: both operands have one dtype, which is float32, float64, or int64.

| input | raises |
|---|---|
| an operand that is not a tensor | `TypeError` |
| a 0-d operand | `RuntimeError` |
| operands of two dtypes | `RuntimeError` |
| bool operands | `NotImplementedError` with a message |
| inner sizes that differ: $m$ of `input`, $m$ of `other` | `RuntimeError` |
| batch shapes that do not broadcast | `RuntimeError` |
| operands on two devices | `RuntimeError` |

The error for bool operands is PyTorch's. The tests accept any `RuntimeError`, which it is. With no message it is a stub to the judge.

**`x.matmul(other)`** is `dd.matmul(x, other)`.

**`x @ other`** is the same for a tensor `other`. For anything else `__matmul__` returns `NotImplemented` and does not raise: Python then asks `other.__rmatmul__`, or raises `TypeError`.

## Example

```python
A = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])     # shape (2, 3)
B = dd.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])  # shape (3, 2)
A @ B                                                 # [[7.0, -1.0], [16.0, -1.0]]
```

There are no batch axes, so $B = 1$. The kernel gets `a` with shape `(1, 2, 3)` and matrix strides `(3, 1)`, `b` with shape `(1, 3, 2)` and matrix strides `(2, 1)`, and a destination of four cells. For `dst[0, 1, 0]`, Figure 1:

- row 1 of `a`: positions 3, 4, 5, the values 4, 5, 6;
- column 0 of `b`: positions 0, 2, 4, the values 1, 0, 2;
- $4 \cdot 1 + 5 \cdot 0 + 6 \cdot 2 = 16$, stored at position 2.

With `v = dd.tensor([1.0, 0.0, -1.0])`:

| expression | kernel shapes $(B, n, m)$, $(B, m, p)$ | result |
|---|---|---|
| `A @ v` | `(1, 2, 3)`, `(1, 3, 1)` | `[-2.0, -2.0]`, shape `(2,)` |
| `v @ B` | `(1, 1, 3)`, `(1, 3, 2)` | `[-1.0, 1.0]`, shape `(2,)` |
| `v @ v` | `(1, 1, 3)`, `(1, 3, 1)` | `2.0`, shape `()` |
| `A.expand(4, 2, 3) @ B` | `(4, 2, 3)`, `(4, 3, 2)`, batch strides 0 | shape `(4, 2, 2)` |
| `A[None] @ v` | `(1, 2, 3)`, `(1, 3, 1)` | shape `(1, 2)` |
| shapes `(5, 1, 2, 3)` and `(4, 3, 6)` | ? | shape ? |
| shapes `(3,)` and `(5, 3, 4)` | ? | shape ? |
| shapes `(5, 2, 3)` and `(4, 3, 2)` | | ? |

## Constraints

- Results are compared with PyTorch 2.15 on shape, dtype, and values, on contiguous, strided, and expanded operands. The kernel is also called directly, with records that have offsets, swapped strides, and strides of 0, and with destinations that already hold other values.
- Float test values are multiples of 0.25, so every sum is exact in any order. Float results are compared within $2 \cdot 10^{-6}$ (float32) and $10^{-12}$ (float64), relative, and int64 results exactly.
- On a device that counts calls, every product is exactly one `matmul` kernel call, and no element is read on the host. An operand is copied only where `reshape` cannot fold its expanded batch axes as a view, and never because it is not contiguous. The tests also run on a device with opaque buffers.
- The tests pass tensors to `x.matmul` and `dd.matmul`.
- No NumPy and no PyTorch in your file.

## Why this matters

A linear layer is one matrix product, and attention is a batched one: `q @ k.mT` multiplies a batch of matrices by a batch of transposed matrices. Because the kernel reads through strides, that transpose costs nothing.

PyTorch decomposes `matmul` in the same way. Its general case computes the broadcast batch shape, expands both operands, reshapes each to three axes, calls `bmm`, and views the result back. One 3-D kernel is then all that a backend has to supply, which is what the device contract of this course asks of a device.
