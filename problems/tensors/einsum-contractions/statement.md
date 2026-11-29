Implement three tensor contractions: attention scores between queries and keys, a bilinear form evaluated per batch row, and a linear projection that applies a separate weight matrix to each attention head. Each function computes a sum of products over named axes, where the pairing and output order of those axes determine the result.

## Specification

```python
def attention_scores(q, k): ...
def bilinear(x, w, y): ...
def per_head_project(x, w): ...
```

**`attention_scores(q, k)`** computes dot products between queries and keys within each batch row and attention head. Here `B` is the batch size, `H` is the number of heads, `T` is the number of query positions, `S` is the number of key positions, and `D` is the head dimension. For every batch index `b`, head `h`, query position `t`, and key position `s`, the output is the dot product over `D`:

$$
\text{out}[b, h, t, s] = \sum_{d} q[b, h, t, d]\; k[b, h, s, d] .
$$

The query position axis comes before the key position axis. Do not divide the scores by $\sqrt{D}$.

**`bilinear(x, w, y)`** evaluates a bilinear form for each batch row independently. Here `x` holds `B` vectors of size `D`, `w` is a `(D, E)` weight matrix, and `y` holds `B` vectors of size `E`. For each batch index `b`, the function returns one scalar:

$$
\text{out}[b] = \sum_{d} \sum_{e} x[b, d]\; w[d, e]\; y[b, e] .
$$

Row `b` of `x` pairs only with row `b` of `y`, never with other batch rows.

**`per_head_project(x, w)`** projects a tensor of `B` batch rows, `H` heads, `T` positions, and feature dimension `D` into output dimension `E` using one `(D, E)` matrix per head:

$$
\text{out}[b, h, t, e] = \sum_{d} x[b, h, t, d]\; w[h, d, e] .
$$

Each head `h` uses its own matrix `w[h]`, shared across all batch rows and sequence positions.

## Shapes

| name | shape | dtype |
|---|---|---|
| `q` | `(B, H, T, D)` | float32 |
| `k` | `(B, H, S, D)` | float32 |
| result of `attention_scores` | `(B, H, T, S)` | float32 |
| `x` in `bilinear` | `(B, D)` | float32 |
| `w` in `bilinear` | `(D, E)` | float32 |
| `y` | `(B, E)` | float32 |
| result of `bilinear` | `(B,)` | float32 |
| `x` in `per_head_project` | `(B, H, T, D)` | float32 |
| `w` in `per_head_project` | `(H, D, E)` | float32 |
| result of `per_head_project` | `(B, H, T, E)` | float32 |

## Mental model

In an `einsum` equation, each letter names an axis. Letters shared across inputs and kept after `->` are paired batch or head dimensions. Letters omitted after `->` are summed over. The exact order of letters after `->` sets the output shape.

| Equation | Input shapes | Output shape | What happens |
|---|---|---|---|
| `"ij,jk->ik"` | `(I, J), (J, K)` | `(I, K)` | Standard matrix multiplication (`j` summed) |
| `"ij,kj->ik"` | `(I, J), (K, J)` | `(I, K)` | Pairwise row dot products without transposing (`j` summed) |
| `"bi,bj->bij"` | `(B, I), (B, J)` | `(B, I, J)` | Per-row outer product (`b` paired, no axis summed) |

> [!WARNING]
> Nothing checks that your index letters match your intent. Putting letters in the wrong order after `->`, or swapping two axes that happen to have the same size, silently produces a transposed result with the expected shape.

> [!WORKED Worked micro-example: translating a sum formula to einsum]
> Suppose `x` has shape `(B, T, D)` and `w` has shape `(B, D)`, and you want $\text{out}[b, t] = \sum_d x[b, t, d]\, w[b, d]$.
>
> ```python
> # 1. Copy each operand's index letters directly from the formula.
> #    x[b, t, d] -> "btd",  w[b, d] -> "bd"
> # 2. Write the output's index letters after "->": out[b, t] -> "bt".
> #    Axis d is omitted after "->", so it is summed; b stays in both inputs and output, so rows pair.
> out = einsum("btd,bd->bt", x, w)
> ```

> [!CHECK What output shape does `einsum("bhtd,bhsd->bhst", q, k)` produce when `q` is `(2, 4, 3, 8)` and `k` is `(2, 4, 5, 8)`?]
> `(2, 4, 5, 3)`. Writing `s` before `t` after `->` transposes the last two axes compared to `"bhts"`.

> [!CHECK In `einsum("bd,de,be->b", x, w, y)`, which axes are summed over and which axis pairs `x` with `y`?]
> Both `d` and `e` are summed over because neither appears after `->`. Axis `b` stays in the output and links row `b` of `x` exclusively to row `b` of `y`.

## Toolkit

Either `einsum` or `@` (batched matrix multiplication) is a valid way to solve this problem. Writing `a @ b` sums the last axis of `a` against the second-to-last axis of `b` and broadcasts all leading axes.

> [!FRAMEWORK torch]
> - `torch.einsum("...", *operands)` evaluates any multi-operand contraction from its index string.
> - `a @ b`, `x.transpose(dim0, dim1)`, and `x.swapaxes(a, b)` express contractions as batched matrix multiplications.

> [!FRAMEWORK jax]
> - `jnp.einsum("...", *operands)` evaluates any multi-operand contraction from its index string.
> - `a @ b`, `jnp.swapaxes(x, a, b)`, and `jnp.transpose(x, axes)` express contractions as batched matrix multiplications.

> [!FRAMEWORK mlx]
> - `mx.einsum("...", *operands)` evaluates any multi-operand contraction from its index string.
> - `a @ b`, `mx.swapaxes(x, a, b)`, and `mx.transpose(x, axes)` express contractions as batched matrix multiplications.

## Example

```python
q = [[[[1.0, 0.0], [0.0, 1.0]]]]  # shape (1, 1, 2, 2), T = 2
k = [[[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]]]  # shape (1, 1, 3, 2), S = 3
attention_scores(q, k)
# [[[[ 1.0,  2.0,  3.0],            # query 0 selects feature 0 of each key
#    [10.0, 20.0, 30.0]]]]          # shape (1, 1, 2, 3), one row per query

x = [[1.0, 2.0], [0.0, 1.0]]  # shape (2, 2)
w = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]  # shape (2, 3)
y = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]  # shape (2, 3)
bilinear(x, w, y)
# [24.0, 5.0]                       # shape (2,)

x = [[[[1.0, 0.0]], [[0.0, 1.0]]]]  # shape (1, 2, 1, 2), H = 2
w = [
    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],  # matrix for head 0
    [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],  # matrix for head 1
]  # shape (2, 2, 3)
per_head_project(x, w)
# [[[[ 1.0,  2.0,  3.0]],           # head 0 selects row 0 of w[0]
#   [[40.0, 50.0, 60.0]]]]          # head 1 selects row 1 of w[1], shape (1, 2, 1, 3)
```

In `bilinear`, row 0 computes `[1, 2] @ w = [9, 12, 15]`, then takes its dot product with `[1, 0, 1]` to get `24.0`. Row 1 computes `[0, 1] @ w = [4, 5, 6]`, then takes its dot product with `[0, 1, 0]` to get `5.0`.

## Constraints

- Results are compared against the reference with a relative tolerance of `1e-4` and an absolute tolerance of `1e-4`, which allows floating-point sums in any order.
- Every dimension size is between `1` and `8`. Any dimension can be `1`, and any two dimensions can be equal.
- Random test inputs have entries in $[-2, 2]$. Hand-written test cases use whole numbers up to `1000`.
- No Python loops are needed.

## Why this matters

`attention_scores` is the core score computation in causal self-attention and grouped-query attention, where `T` and `S` differ as soon as a KV cache is used. Multi-head latent attention applies one matrix per head with `"hcq,btq->bhtc"`, the same head-pairing pattern as `per_head_project`. Similarly, the gated delta rule reads a per-head memory matrix with `"hvk,hk->hv"`, and grouped quantized matrix multiplication contracts group by group with `"...gk,ogk->...og"`.

Unit tests often use square shapes, such as equal query and key lengths or square projection matrices. On those shapes, a transposed contraction returns the right shape with completely wrong values, causing silent bugs during training or inference.
