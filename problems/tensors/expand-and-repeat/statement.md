Implement three functions that enlarge a tensor by repeating its elements: duplicating key/value heads for shared query heads, copying batch rows for beam search, and broadcasting a single position vector across a batch. Copies along an axis can be laid out in two different orders that produce the exact same shape, and frameworks disagree on which order `repeat` refers to.

## Specification

```python
def repeat_kv_heads(k, n_rep): ...
def expand_for_beams(x, K): ...
def tile_positions(pos, B): ...
```

**`repeat_kv_heads(k, n_rep)`** repeats key/value head groups so that each group serves `n_rep` consecutive query heads. Here `B` is the batch size, `G` is the number of key/value groups, `T` is the sequence length, and `D` is the head dimension. The output has `G * n_rep` heads, where group `g` fills `n_rep` adjacent slots:

$$
\text{out}[b,\ g \cdot n_{\text{rep}} + r] = k[b, g] \qquad \text{for } 0 \le r < n_{\text{rep}} .
$$

Equivalently, output head `h` reads from group `h // n_rep`.

**`expand_for_beams(x, K)`** duplicates each row of token IDs `x` (of `B` prompts and length `T`) `K` times consecutively along the batch axis:

$$
\text{out}[b \cdot K + j] = x[b] \qquad \text{for } 0 \le j < K .
$$

The `K` beams for prompt `b` occupy rows `b * K` through `b * K + K - 1`.

**`tile_positions(pos, B)`** repeats a 1D vector of `T` position indices across a new leading batch axis of size `B`:

$$
\text{out}[b, t] = \text{pos}[t] .
$$

Additional requirements:

- `x` and `pos` use your framework's default integer dtype (`int64` in PyTorch, `int32` in JAX and MLX). `expand_for_beams` and `tile_positions` may return any integer width.
- `n_rep`, `K`, and `B` are Python `int`s of at least `1`. When `n_rep == 1` or `K == 1`, the output values match the input.
- Results are compared by value. Both an expanded view (sharing memory with the input) and a freshly allocated copy are accepted.

## Shapes

| name | shape | dtype |
|---|---|---|
| `k` | `(B, G, T, D)` | float32 |
| result of `repeat_kv_heads` | `(B, G * n_rep, T, D)` | float32 |
| `x` | `(B, T)` | integer |
| result of `expand_for_beams` | `(B * K, T)` | integer |
| `pos` | `(T,)` | integer |
| result of `tile_positions` | `(B, T)` | integer |

## Mental model

Repeating an axis can lay out copies in two different orders with the exact same shape. For `v = [10, 20]`:

| operation | result | entry `i` reads | layout |
|---|---|---|---|
| interleave each item twice | `[10, 10, 20, 20]` | `v[i // 2]` | consecutive copies in place |
| tile whole axis twice | `[10, 20, 10, 20]` | `v[i % 2]` | whole axis repeated again |
| `v[:, None]` -> `(2, 2)` -> `(4,)` | `[10, 10, 20, 20]` | `v[i // 2]` | size-1 axis **after** -> interleave |
| `v[None, :]` -> `(2, 2)` -> `(4,)` | `[10, 20, 10, 20]` | `v[i % 2]` | size-1 axis **before** -> tile |
| broadcast `(2,)` to `(3, 2)` | `[[10, 20], [10, 20], [10, 20]]` | `v[t]` | stretches a new leading axis |

To repeat an axis of size `> 1` with `expand` or `broadcast_to`, insert a size-1 axis with `None`, expand it, and merge it with `reshape`. Placing `None` after the axis interleaves; placing `None` before it tiles.

> [!WARNING]
> `repeat` tiles the whole axis in PyTorch, but interleaves each element in JAX, MLX, and NumPy. Porting code between them preserves the output shape while silently changing the element order.

> [!CHECK If `g = [0, 1]` has shape `(2,)`, what values does `g[None, :]` expanded to `(3, 2)` and reshaped to `(6,)` produce?]
> `[0, 1, 0, 1, 0, 1]` (tiled). Because the new size-1 axis sits before `g`, `g` stays on the fastest-varying last axis during the row-major reshape.

> [!CHECK What shape do you get if you omit `dim` or `axis` when calling `repeat_interleave(x, 2)` or `repeat(x, 2)` on a `(2, 3)` tensor?]
> `(12,)`. Without an axis argument, all three frameworks flatten `x` to 1D before repeating every element.

## Toolkit

> [!FRAMEWORK torch]
> - `t.repeat_interleave(n, dim=d)` repeats each element `n` times in place along axis `d` (`[a, b] -> [a, a, b, b]`).
> - `t.expand(*sizes)` returns a zero-copy view that stretches size-1 axes (pass `-1` to keep an axis size; example: `t[None, :].expand(4, -1)`).
> - `torch.tile(t, reps)` and `t.repeat(*reps)` tile the whole axis (`[a, b] -> [a, b, a, b]`).

> [!FRAMEWORK jax]
> - `jnp.repeat(t, n, axis=d)` repeats each element `n` times in place along axis `d` (`[a, b] -> [a, a, b, b]`).
> - `jnp.broadcast_to(t, shape)` broadcasts `t` to `shape` by right-aligning shapes (example: `jnp.broadcast_to(t, (4, 3))` for a 1D array of length 3). Note: `-1` is not accepted in `shape`.
> - `jnp.tile(t, reps)` tiles the whole axis (`[a, b] -> [a, b, a, b]`).

> [!FRAMEWORK mlx]
> - `mx.repeat(t, n, axis=d)` repeats each element `n` times in place along axis `d` (`[a, b] -> [a, a, b, b]`).
> - `mx.broadcast_to(t, shape)` broadcasts `t` to `shape` by right-aligning shapes without adding memory when evaluated (example: `mx.broadcast_to(t, (4, 3))` for a 1D array of length 3). Note: `-1` is not accepted in `shape`.
> - `mx.tile(t, reps)` tiles the whole axis (`[a, b] -> [a, b, a, b]`).

> [!WORKED Worked micro-example: repeating columns of a 2D matrix in place]
> Suppose `m = [[1, 2], [3, 4]]` (shape `(2, 2)`) and we want every column repeated 3 times consecutively to shape `(2, 6)`.
>
> ```python
> # 1. Repeat each entry along axis 1 (columns) 3 times in place.
> #    PyTorch: m.repeat_interleave(3, dim=1)
> #    JAX/MLX: repeat(m, 3, axis=1)
> out = [[1, 1, 1, 2, 2, 2], [3, 3, 3, 4, 4, 4]]
>
> # 2. Equivalent view + merge construction: insert size-1 axis AFTER axis 1 -> (2, 2, 1),
> #    broadcast to (2, 2, 3), then reshape to (2, 6).
> ```

## Example

```python
k = [[[[0.0, 1.0]], [[100.0, 101.0]]]]  # shape (1, 2, 1, 2), groups 0 and 1
repeat_kv_heads(k, n_rep=2)
# [[[[  0.0,   1.0]],               # head 0 from group 0
#   [[  0.0,   1.0]],               # head 1 from group 0
#   [[100.0, 101.0]],               # head 2 from group 1
#   [[100.0, 101.0]]]]              # head 3 from group 1, shape (1, 4, 1, 2)

x = [[1, 2, 3], [4, 5, 6]]  # shape (2, 3)
expand_for_beams(x, K=2)
# [[1, 2, 3],
#  [1, 2, 3],
#  [4, 5, 6],
#  [4, 5, 6]]                       # shape (4, 3)

pos = [0, 1, 2]  # shape (3,)
tile_positions(pos, B=2)
# [[0, 1, 2],
#  [0, 1, 2]]                       # shape (2, 3)
```

Using the tiled order instead would produce heads `0, 1, 0, 1` and rows `[1, 2, 3], [4, 5, 6], [1, 2, 3], [4, 5, 6]`, with the exact same shapes.

## Constraints

- Results are compared against the reference for exact equality because values are only copied.
- `B`, `G`, `T`, and `D` are between `1` and `8`, and `n_rep` and `K` are between `1` and `4`. Any dimension can be `1`, and any two dimensions can be equal.
- Token IDs and positions lie in $[0, 1000)$.
- No Python loops are needed.

## Why this matters

Grouped-query attention repeats each key/value head for the query heads that share it, using the interleaved order of `repeat_kv_heads`. If you tile instead, most query heads attend to another group's keys while the output still has the expected shape. State-space models repeat group parameters across heads the same way. Sparse expert dispatch builds token indices for `(token, expert)` pairs with `repeat_interleave`, and heavy-hitter KV eviction expands a 1D vector of sequence positions across both batch and head axes, just like `tile_positions` with an extra axis.

Batched beam search duplicates every prompt `K` times before decoding. All downstream bookkeeping relies on row `i` belonging to prompt `i // K`, which silently breaks if the rows are tiled instead of interleaved.
