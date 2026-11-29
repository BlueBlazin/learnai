Implement three functions that build boolean masks from position indices without reading any data. Each function broadcasts two index vectors against each other and compares them element by element.

## Specification

```python
def length_mask(lengths, T, side): ...
def band_mask(T, w): ...
def same_segment(seg): ...
```

**`length_mask(lengths, T, side)`** builds a padding mask for a batch of `B` sequences padded to a common length `T`, where `lengths` is a 1D integer tensor of length `B`. Row `b` contains `lengths[b]` real tokens and `T - lengths[b]` padding tokens, and `side` specifies which end holds the padding. The function returns a `(B, T)` boolean mask that is true at real tokens and false at padding:

- `side == "right"` (real tokens first, padding at the end): `out[b, j]` is true when $j < \text{lengths}[b]$.
- `side == "left"` (padding first, real tokens at the end): `out[b, j]` is true when $j \ge T - \text{lengths}[b]$.

Row `b` has exactly `lengths[b]` true entries. A row of length `0` is all false, and a row of length `T` is all true. No other value of `side` is passed.

**`band_mask(T, w)`** builds a `(T, T)` boolean causal sliding-window mask of width `w`. Row `i` can attend to column `j` when `j` is at or before `i` and fewer than `w` positions behind `i`:

$$
\text{out}[i, j] = \big(0 \le i - j < w\big) .
$$

Row `i` has $\min(i + 1, w)$ true entries, ending on the main diagonal `j = i`. The window width `w` may be larger than `T`.

**`same_segment(seg)`** takes a 1D tensor of `T` segment IDs and returns a `(T, T)` boolean mask that is true where positions `i` and `j` share the same segment ID:

$$
\text{out}[i, j] = \big(\text{seg}[i] = \text{seg}[j]\big) .
$$

Segment IDs are arbitrary non-negative integers. Equal IDs do not need to be adjacent, and IDs do not need to start at `0`.

`lengths` and `seg` use your framework's default integer dtype (`int64` in PyTorch, `int32` in JAX and MLX). `T` and `w` are positive Python ints, and `side` is `"left"` or `"right"`. Every function must return a **boolean** tensor, not an integer or float tensor of zeros and ones.

## Shapes

| name | shape | dtype |
|---|---|---|
| `lengths` | `(B,)` | integer |
| result of `length_mask` | `(B, T)` | bool |
| result of `band_mask` | `(T, T)` | bool |
| `seg` | `(T,)` | integer |
| result of `same_segment` | `(T, T)` | bool |

## Mental model

A 2D boolean mask is a table of comparisons between a row index and a column index. Reshaping one 1D vector into a `(n, 1)` column and another into a `(1, m)` row lets a single comparison operator evaluate every `(row, column)` pair at once.

| Expression (with `T = 4`, `n = 2`) | Result for `pos = [0, 1, 2, 3]` | What it marks |
|---|---|---|
| `pos < n` | `[True, True, False, False]` | First `n` positions (right-padded) |
| `pos >= T - n` | `[False, False, True, True]` | Last `n` positions (left-padded) |
| `pos <= n` | `[True, True, True, False]` | Off-by-one: marks `n + 1` entries |

> [!WARNING]
> In Python, `&` and `|` bind more tightly than comparison operators, so `a >= 0 & a < w` parses as `a >= (0 & a) < w`. Always wrap each comparison in parentheses. Chained comparisons (`0 <= a < w`) and the keywords `and`, `or`, and `not` also fail on multi-element tensors because they ask the tensor for a single truth value.

> [!WORKED Worked micro-example: strict upper triangle]
> Suppose you want a `(3, 3)` boolean mask where `out[i, j]` is true when `i < j`.
>
> ```python
> # 1. Build a (3, 1) column of row indices and a (1, 3) row of column indices.
> rows = arange(3)[:, None]   # [[0], [1], [2]]
> cols = arange(3)[None, :]   # [[0, 1, 2]]
>
> # 2. Compare them to broadcast into a (3, 3) boolean table.
> mask = rows < cols
> # [[False,  True,  True],
> #  [False, False,  True],
> #  [False, False, False]]
> ```

> [!CHECK What shape does `arange(3)[:, None] < arange(4)[None, :]` produce, and how many `True` entries are in row 1?]
> Shape `(3, 4)`. Row 1 compares `1 < [0, 1, 2, 3]`, which yields `[False, False, True, True]` (two `True` entries).

> [!CHECK For `T = 4` and `lengths = [0, 4]`, what does `pos >= T - n` produce for each row?]
> For `n = 0`, `pos >= 4` is all `False` because positions end at `3`. For `n = 4`, `pos >= 0` is all `True`.

## Toolkit

> [!FRAMEWORK torch]
> - `torch.arange(n)` builds the 1D tensor `0, 1, ..., n - 1` in `int64`.
> - Index with `None` (`v[:, None]` or `v[None, :]`) to insert a size-1 axis for broadcasting.
> - Comparisons (`<`, `<=`, `>=`, `==`) broadcast and return a `bool` tensor.
> - Combine boolean tensors elementwise with `&` (and), `|` (or), and `~` (not).

> [!FRAMEWORK jax]
> - `jnp.arange(n)` builds the 1D array `0, 1, ..., n - 1` in `int32`.
> - Index with `None` (`v[:, None]` or `v[None, :]`) to insert a size-1 axis for broadcasting.
> - Comparisons (`<`, `<=`, `>=`, `==`) broadcast and return a `bool` array.
> - Combine boolean arrays elementwise with `&` (and), `|` (or), and `~` (not).

> [!FRAMEWORK mlx]
> - `mx.arange(n)` builds the 1D array `0, 1, ..., n - 1` in `int32`.
> - Index with `None` (`v[:, None]` or `v[None, :]`) to insert a size-1 axis for broadcasting.
> - Comparisons (`<`, `<=`, `>=`, `==`) broadcast and return a `bool` array.
> - Combine boolean arrays elementwise with `&` (and), `|` (or), and `~` (not).

## Example

```python
length_mask([3, 1, 4], T=4, side="right")
# [[ True,  True,  True, False],
#  [ True, False, False, False],
#  [ True,  True,  True,  True]]             # shape (3, 4)

length_mask([3, 1, 4], T=4, side="left")
# [[False,  True,  True,  True],
#  [False, False, False,  True],
#  [ True,  True,  True,  True]]

band_mask(T=4, w=2)
# [[ True, False, False, False],             # row 0 sees column 0
#  [ True,  True, False, False],             # row 1 sees columns 0 and 1
#  [False,  True,  True, False],             # row 2 sees columns 1 and 2
#  [False, False,  True,  True]]

same_segment([7, 7, 2, 7])
# [[ True,  True, False,  True],
#  [ True,  True, False,  True],
#  [False, False,  True, False],
#  [ True,  True, False,  True]]
```

## Constraints

- Results must be boolean tensors and are checked for exact equality against the reference.
- $1 \le B \le 16$, $1 \le T \le 16$, $0 \le \text{lengths}[b] \le T$, and $1 \le w \le 32$.
- Segment IDs lie in $[0, 1000]$.
- No Python loops are needed.

## Why this matters

Causal and Padding Masks combines a real-token mask with a causal mask using the same two meanings of `side`, and Gathering the Last Real Token locates the final token from those same lengths. Sliding-Window Attention hides every position outside `band_mask`. Frequency and Presence Penalties separates prompt tokens from generated tokens by comparing `arange(T)` against a `(B, 1)` column of lengths.

Confusing `<` with `<=` shifts any of these masks by one position. An off-by-one mask lets a model attend to a padding token or one extra past token, changing outputs silently without raising an error.
