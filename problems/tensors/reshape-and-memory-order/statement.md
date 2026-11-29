Implement three functions that rearrange tensor elements without modifying their values. `group_columns` splits each row of a matrix into fixed-size groups, `interleave` alternates elements from two tensors along the last axis, and `patchify` divides a batch of 2D images into square patches.

## Specification

```python
def group_columns(w, g): ...
def interleave(a, b): ...
def patchify(x, p): ...
```

**`group_columns(w, g)`** takes a 2D tensor `w` of shape `(R, C)` and a Python `int` `g` that divides `C`. It splits the columns of every row into `C / g` consecutive groups of size `g`. For row `r`, group `k`, and within-group index `i`, the output has shape `(R, C / g, g)` with

$$
\text{out}[r, k, i] = w[r,\; k\,g + i] .
$$

**`interleave(a, b)`** takes two tensors `a` and `b` of the same shape `(..., n)`, with 1 to 3 axes, and alternates their elements along the last axis. For each index `i` along the last axis, the output has shape `(..., 2n)` with

$$
\text{out}[\ldots, 2i] = a[\ldots, i], \qquad \text{out}[\ldots, 2i + 1] = b[\ldots, i] .
$$

**`patchify(x, p)`** takes a batch of 2D images `x` of shape `(B, H, W)` and a Python `int` `p` that divides both `H` and `W`. It partitions each image into a grid of `H / p` patch rows and $n_w = W / p$ patch columns, where each patch is `p` by `p`. Patches are numbered left to right and then top to bottom, and pixels inside each patch follow the same row-major order. For batch index `b`, patch row `i`, patch column `j`, and in-patch pixel coordinates `(u, v)`, the output has shape `(B, (H / p) * (W / p), p * p)` with

$$
\text{out}[b,\; i\,n_w + j,\; u\,p + v] = x[b,\; i\,p + u,\; j\,p + v] .
$$

Each function returns a float32 tensor containing the exact elements of its inputs, each once, rearranged. Whether the result shares memory with the input does not matter.

## Shapes

| name | shape | dtype |
|---|---|---|
| `w` | `(R, C)` | float32 |
| result of `group_columns` | `(R, C / g, g)` | float32 |
| `a`, `b` | `(..., n)` | float32 |
| result of `interleave` | `(..., 2n)` | float32 |
| `x` | `(B, H, W)` | float32 |
| result of `patchify` | `(B, (H / p) * (W / p), p * p)` | float32 |

## Mental model

A tensor's elements have one **row-major** flat order in which the last index changes fastest. For example, `[[0, 1, 2], [3, 4, 5]]` reads left to right, then top to bottom, as `0, 1, 2, 3, 4, 5`.

- **`reshape`** keeps that flat order intact and only redraws axis boundaries (splitting one axis or merging adjacent axes).
- **`permute` and `transpose`** reorder axes, changing which index moves fastest and therefore changing the row-major traversal order.
- **`stack`** joins tensors along a brand-new axis.

Suppose `m = [[0, 1, 2], [3, 4, 5]]` (shape `(2, 3)`), and `a = [1, 2]`, `b = [10, 20]`:

| operation | output shape | flat row-major order | what happened |
|---|---|---|---|
| `m.reshape(3, 2)` | `(3, 2)` | `0, 1, 2, 3, 4, 5` | redraws boundaries only |
| `m.T` (transpose `(1, 0)`) | `(3, 2)` | `0, 3, 1, 4, 2, 5` | changes traversal order to column-first |
| `stack((a, b), axis=0)` | `(2, 2)` | `1, 2, 10, 20` | all of `a`, then all of `b` |
| `stack((a, b), axis=-1)` | `(2, 2)` | `1, 10, 2, 20` | alternates `a[i], b[i]` pairs |

![Compare how reshape redraws boundaries over the flat buffer while transpose changes strides and reading order.](interactive:reshape-strides)

> [!WARNING]
> Getting the right output shape does not guarantee the right rearrangement. `reshape` accepts any target shape with the same element count and never raises an error when values land in the wrong positions.

> [!CHECK On a `(1, 4, 4)` image, why does `x.reshape(1, 4, 4)` fail to form `2 x 2` patches even though the shape matches?]
> `reshape` never reorders the flat pixels. The first row `[0, 1, 2, 3]` spans the top rows of two side-by-side patches instead of collecting `[0, 1, 4, 5]`.

> [!CHECK After splitting `(B, H, W)` into `(B, H // p, p, W // p, p)`, why must you reorder axes before the final reshape?]
> The patch grid axes `(H // p, W // p)` are separated by the in-patch row axis `p`, and `reshape` can only merge adjacent axes.

## Toolkit

> [!FRAMEWORK torch]
> - `t.reshape(*shape)` splits one axis or merges adjacent axes without reordering flat elements (example: splitting `(6,)` into `(2, 3)`). Use `reshape` instead of `view` after `permute`, since `permute` creates a non-contiguous view.
> - `torch.stack((u, v), dim=-1)` creates a new last axis of size 2 pairing `u[..., i]` with `v[..., i]`.
> - `t.permute(0, 2, 1)` reorders all axes to the given order (here swapping axes 1 and 2 of a 3D tensor). Note: `t.transpose(d1, d2)` in PyTorch swaps only two axes.

> [!FRAMEWORK jax]
> - `t.reshape(*shape)` splits one axis or merges adjacent axes without reordering flat elements (example: splitting `(6,)` into `(2, 3)`).
> - `jnp.stack((u, v), axis=-1)` creates a new last axis of size 2 pairing `u[..., i]` with `v[..., i]`.
> - `jnp.transpose(t, (0, 2, 1))` (or `t.transpose(0, 2, 1)`) reorders all axes to the given order.

> [!FRAMEWORK mlx]
> - `t.reshape(*shape)` splits one axis or merges adjacent axes without reordering flat elements (example: splitting `(6,)` into `(2, 3)`).
> - `mx.stack((u, v), axis=-1)` creates a new last axis of size 2 pairing `u[..., i]` with `v[..., i]`.
> - `mx.transpose(t, (0, 2, 1))` (or `t.transpose(0, 2, 1)`) reorders all axes to the given order.

> [!WORKED Worked micro-example: separating interleaved pairs into two halves]
> Suppose `z = [[1, 10, 2, 20, 3, 30]]` (shape `(1, 6)`) holds 3 interleaved `(x, y)` pairs and we want `[[1, 2, 3, 10, 20, 30]]`.
>
> ```python
> # 1. Split the last axis into (num_pairs, 2) so each pair is explicit -> shape (1, 3, 2).
> z = z.reshape(1, 3, 2)
>
> # 2. Move the pair-member axis before num_pairs so all x come before all y -> shape (1, 2, 3).
> z = z.transpose(0, 2, 1)  # permute(0, 2, 1) in PyTorch
>
> # 3. Merge the last two axes back into one flat row -> shape (1, 6).
> out = z.reshape(1, 6)  # [[1, 2, 3, 10, 20, 30]]
> ```

## Example

```python
w = [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]]  # shape (2, 6)
group_columns(w, 3)
# [[[0.0, 1.0, 2.0], [3.0,  4.0,  5.0]],
#  [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]]          # shape (2, 2, 3)

interleave([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
# [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]

x = [
    [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]]
]  # shape (1, 4, 4)
patchify(x, 2)
# [[[ 0.0,  1.0,  4.0,  5.0],                     # patch 0: top left
#   [ 2.0,  3.0,  6.0,  7.0],                     # patch 1: top right
#   [ 8.0,  9.0, 12.0, 13.0],                     # patch 2: bottom left
#   [10.0, 11.0, 14.0, 15.0]]]                    # patch 3: bottom right
#                                                 # shape (1, 4, 4)
```

In the `patchify` example, the output has the same shape `(1, 4, 4)` as `x`, yet `x` itself is not the answer. Its first row `[0.0, 1.0, 2.0, 3.0]` spans the top rows of two different patches rather than forming one `2 x 2` patch.

## Constraints

- Results are compared with the reference exactly, because no arithmetic is performed.
- Every dimension size is between 1 and 16. Edge cases `g = 1`, `g = C`, `p = 1`, and `p = H = W` all occur.
- Inputs are freshly created tensors, contiguous in memory.
- No Python loops are needed.

## Why this matters

Splitting and merging attention heads in a transformer is `group_columns` followed by a transpose, and its inverse. Rotary Position Embeddings (RoPE) rotate even and odd features separately and recombine them with `interleave`. Quantized model runners unpack two 4-bit codes from every byte the same way. `patchify` is the first layer of every vision encoder.

All of these operations share the same silent failure mode. A wrong reshape still produces the expected shape, so later layers run without raising an error while reading values from the wrong positions.
