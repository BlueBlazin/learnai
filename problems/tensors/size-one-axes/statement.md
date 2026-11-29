Implement three tensor functions (`normalize_over`, `last_step`, and `column`) that control whether a size-1 axis is preserved or removed. Each function must return the exact target shape even when a batch, sequence, or feature axis happens to have size 1.

## Specification

```python
def normalize_over(x, dim): ...
def last_step(x): ...
def column(x, j): ...
```

**`normalize_over(x, dim)`** divides `x` by its sum along axis `dim`. The input `x` has between 1 and 4 axes and strictly positive entries, so no sum is zero. The integer `dim` may be negative, where `-1` refers to the last axis. The output has the same shape as `x`, and every slice along `dim` sums to 1. For a 2D matrix with `dim = 1`:

$$
\text{out}[i, j] = \frac{x[i, j]}{\sum_{k} x[i, k]} .
$$

**`last_step(x)`** takes a 3D tensor `x` of shape `(B, T, D)` (batch size `B`, sequence length `T`, feature size `D`) and returns the final time step of each batch item with shape `(B, D)`:

$$
\text{out}[b, d] = x[b, T - 1, d] .
$$

**`column(x, j)`** takes a 2D tensor `x` of shape `(B, V)` and a Python integer `j` ($0 \le j < V$), and returns column `j` as a 2D column tensor of shape `(B, 1)`:

$$
\text{out}[b, 0] = x[b, j] .
$$

These output shapes apply to every input. `last_step` always returns a 2D tensor even when `B = 1` or `D = 1`, and `column` always returns a 2D tensor even when `B = 1`.

## Shapes

| name | shape | dtype |
|---|---|---|
| `x` of `normalize_over` | `(d_1, ..., d_k)`, $1 \le k \le 4$ | float32 |
| result of `normalize_over` | `(d_1, ..., d_k)` | float32 |
| `x` of `last_step` | `(B, T, D)` | float32 |
| result of `last_step` | `(B, D)` | float32 |
| `x` of `column` | `(B, V)` | float32 |
| result of `column` | `(B, 1)` | float32 |

## Mental model

Every indexing or reduction operation follows a fixed rule for keeping or dropping axes, regardless of runtime axis sizes:

- An integer index removes its axis; a slice keeps its axis, even when the slice length is 1.
- A reduction drops the reduced axis unless you keep it explicitly (`keepdim=True` or `keepdims=True`).
- Calling `squeeze` with an explicit axis removes only that named size-1 axis.

Suppose `x` has shape `(1, 3, 2)` (a single-item batch):

| expression | output shape | why |
|---|---|---|
| `sum` along axis 1 (default) | `(1, 2)` | reduction drops axis 1 |
| `sum` along axis 1 (keep axis) | `(1, 1, 2)` | axis 1 stays at size 1 and broadcasts back over `x` |
| `x[:, -1]` | `(1, 2)` | integer index `-1` drops axis 1 and keeps `B = 1` |
| `x[:, -1:]` | `(1, 1, 2)` | slice keeps axis 1 with size 1 |
| `x[:, -1:].squeeze()` | `(2,)` | bare `squeeze()` drops both axis 1 and the `B = 1` batch axis |

> [!WARNING]
> Calling `squeeze()` with no argument removes **every** axis of size 1, including a batch axis that happens to have size 1 for a single input. Code using bare `squeeze()` passes every test where `B > 1` and breaks on a batch of size 1.

> [!CHECK If `x` has shape `(3, 3)`, what happens when you divide `x` by its row sums without keeping the reduced axis?]
> It runs silently and returns the wrong values. The `(3,)` row sums right-align with the columns of `(3, 3)`, dividing column `j` by row `j`'s sum.

> [!CHECK If `x` has shape `(1, 4, 1)`, what shape does `x[:, -1]` return?]
> `(1, 1)`. Integer indexing on axis 1 removes only axis 1 and never drops `B = 1` or `D = 1`.

## Toolkit

> [!FRAMEWORK torch]
> - `t.sum(dim=d, keepdim=True)` reduces along axis `d` (including negative axes) while keeping axis `d` at size 1.
> - `t[:, 0]` drops axis 1 with an integer index; `t[:, 0:1]` (or `t[:, 0, None]`) keeps axis 1 at size 1.
> - `t.squeeze(d)` removes only the named size-1 axis `d`.

> [!FRAMEWORK jax]
> - `jnp.sum(t, axis=d, keepdims=True)` reduces along axis `d` (including negative axes) while keeping axis `d` at size 1.
> - `t[:, 0]` drops axis 1 with an integer index; `t[:, 0:1]` (or `t[:, 0, None]`) keeps axis 1 at size 1.
> - `jnp.squeeze(t, axis=d)` (or `t.squeeze(d)`) removes only the named size-1 axis `d`.

> [!FRAMEWORK mlx]
> - `mx.sum(t, axis=d, keepdims=True)` reduces along axis `d` (including negative axes) while keeping axis `d` at size 1.
> - `t[:, 0]` drops axis 1 with an integer index; `t[:, 0:1]` (or `t[:, 0, None]`) keeps axis 1 at size 1.
> - `mx.squeeze(t, axis=d)` (or `t.squeeze(d)`) removes only the named size-1 axis `d`.

> [!WORKED Worked micro-example: centering each row of a matrix by its mean]
> Suppose `m = [[2.0, 4.0, 6.0], [10.0, 20.0, 30.0]]` (shape `(2, 3)`) and we want to subtract each row's mean from its entries.
>
> ```python
> # 1. Compute row means while keeping axis 1 at size 1 -> shape (2, 1).
> row_mean = m.mean(axis=1, keepdims=True)  # [[4.0], [20.0]] (dim=1, keepdim=True in PyTorch)
>
> # 2. Subtract: (2, 3) - (2, 1) broadcasts each row's mean across its 3 columns.
> centered = m - row_mean  # [[-2.0, 0.0, 2.0], [-10.0, 0.0, 10.0]]
> ```

## Example

```python
x = [[1.0, 1.0, 2.0], [3.0, 4.0, 1.0]]  # shape (2, 3)
normalize_over(x, 1)  # row sums are 4 and 8
# [[0.25,  0.25, 0.5  ],
#  [0.375, 0.5,  0.125]]
normalize_over(x, 0)  # column sums are 4, 5, and 3
# [[0.25, 0.2, 0.6667],
#  [0.75, 0.8, 0.3333]]

x = [
    [[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]],
    [[100.0, 101.0], [110.0, 111.0], [120.0, 121.0]],
]  # shape (2, 3, 2)
last_step(x)  # [[20.0, 21.0], [120.0, 121.0]], shape (2, 2)

y = [[[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]]]  # shape (1, 2, 4)
last_step(y)  # [[10.0, 11.0, 12.0, 13.0]], shape (1, 4)

x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]  # shape (2, 3)
column(x, 1)  # [[2.0], [5.0]], shape (2, 1)
```

`last_step(y)` has shape `(1, 4)` rather than `(4,)` because a batch of one item is still a batch.

## Constraints

- `normalize_over` is compared against the reference with a relative tolerance of `1e-4` and an absolute tolerance of `1e-6`. `last_step` and `column` copy values and are compared exactly.
- Every axis size is between 1 and 16. Entries of the input to `normalize_over` lie in $[0.5, 4]$.
- $-k \le \text{dim} < k$ for an input with $k$ axes.
- No Python loops are needed.

## Why this matters

RMSNorm, softmax, and top-k/top-p renormalization all divide by a reduction whose axis must be kept, just like `normalize_over`. Unembedding Only What You Need starts with `last_step`. Gathering the Last Real Token expects a `(B, V)` output, where a bare `squeeze()` passes every case except a single-item batch or a size-1 vocabulary.

In production inference servers, this bug passes batched load tests and fails only when a lone request arrives as a batch of size 1. At that point, the dropped batch axis either triggers a shape error downstream or broadcasts silently against the wrong dimension.
