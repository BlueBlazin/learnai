Implement Liger-Kernel-style chunked linear cross-entropy with a Triton kernel (`cross_entropy_fwd_bwd_kernel`) and a PyTorch driver (`fused_linear_cross_entropy`). Instead of materializing the full `(N, V)` logit matrix and its gradient, you process sequence chunks of size `chunk_size`, run online log-sum-exp and in-place gradient overwrite inside Triton, and accumulate gradients for the hidden states and classifier weights immediately.

## Background

In language model training, the output head projects hidden states `H` of shape `(N, D)` through classifier weights `W` of shape `(V, D)` to produce logits `X = H @ W.T` of shape `(N, V)`, where `N` is the number of tokens, `D` is the hidden width, and `V` is the vocabulary size. For `N = 4096` and `V = 128256` in `float32`, storing `X` and its gradient `dX` takes over 4 GB of memory for a single layer.

Chunked linear cross-entropy avoids allocating `(N, V)`. For each chunk of `C` tokens (`C <= chunk_size`), it projects only `X_c = H_c @ W.T` of shape `(C, V)`, computes each token's loss and overwrites `X_c` in place with `dX_c` inside a Triton kernel, then computes `dH_c = dX_c @ W` and accumulates `dW += dX_c.T @ H_c` before discarding `X_c`. Peak logit memory drops from $O(N \cdot V)$ to $O(C \cdot V)$ with no mathematical approximation.

## Specification

```python
from learnai.kit import tritonshim as tl


@tl.jit
def cross_entropy_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    stride_row,
    n_cols,
    n_valid,
    ignore_index,
    BLOCK_V: tl.constexpr,
): ...


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 32,
    ignore_index: int = -100,
    block_v: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
```

### `cross_entropy_fwd_bwd_kernel`

Launch `cross_entropy_fwd_bwd_kernel` on a 1-D grid `(C,)`, where `C` is the number of tokens in the chunk. `logits_ptr` points to a contiguous `(C, V)` `float32` tensor with row stride `stride_row` and column count `n_cols = V`. `targets_ptr` points to `(C,)` integer target class IDs, and `losses_ptr` points to `(C,)` `float32` per-token losses. `n_valid` is the total number of non-ignored tokens across the entire sequence (`n_valid >= 1`), `ignore_index` marks excluded targets, and `BLOCK_V` is a power-of-two vocabulary tile size.

Program `r = tl.program_id(0)` owns row `r`:

- **Ignored tokens (`target == ignore_index`).** Store `0.0` into `losses_ptr + r`, overwrite all `n_cols` elements of row `r` in `logits_ptr` with `0.0` (looping in `BLOCK_V` tiles with `mask = cols < n_cols`), and return.
- **Valid tokens (`target != ignore_index`).**
  1. **Pass 1 (online log-sum-exp).** Maintain running maximum `m` (initialized to `-inf`) and scaled denominator `d` (initialized to `0.0`). Loop `start` over `range(0, n_cols, BLOCK_V)`: load `x` with `mask = cols < n_cols` and `other=float("-inf")`, update $m_{\text{new}} = \max(m, \max_j x_j)$, $d \leftarrow d \cdot e^{m - m_{\text{new}}} + \sum_j e^{x_j - m_{\text{new}}}$, and $m \leftarrow m_{\text{new}}$. Then compute $\text{LSE}_r = m + \log d$.
  2. **Per-token loss.** Load $x_{r, y_r}$ at `row_ptr + target` and store $\text{LSE}_r - x_{r, y_r}$ into `losses_ptr + r`.
  3. **Pass 2 (in-place gradient overwrite).** Loop `start` over `range(0, n_cols, BLOCK_V)`: load `x` with the same mask, compute probabilities $p_v = \exp(x_v - \text{LSE}_r)$, and overwrite `row_ptr + cols` in place with:

$$
\frac{\partial \mathcal{L}}{\partial x_{r, v}} = \frac{p_v - \mathbb{I}(v = y_r)}{N_{\text{valid}}}
$$

where $\mathbb{I}(v = y_r)$ is `1.0` when column index `v` equals `target` and `0.0` otherwise, and $N_{\text{valid}}$ is `n_valid`.

### `fused_linear_cross_entropy`

Compute the mean cross-entropy loss and exact gradients `(loss, d_hidden, d_weight)` for `logits = hidden @ weight.T` against `targets`, without modifying `hidden`, `weight`, or `targets` in place.

- Count `n_valid = int((targets != ignore_index).sum().item())`.
- **All-ignored edge case (`n_valid == 0`).** Return `(loss, d_hidden, d_weight)` where `loss` is a 0-D `float32` tensor of `0.0`, and `d_hidden` and `d_weight` are all zeros with the shapes of `hidden` and `weight`.
- **Chunk loop (`n_valid > 0`).** Iterate `start` from `0` to `N` in steps of `chunk_size` with `end = min(start + chunk_size, N)`:
  1. Slice `h_c = hidden[start:end].contiguous()` and `t_c = targets[start:end].contiguous()`.
  2. Project chunk logits `x_c = (h_c @ weight.T).contiguous()` of shape `(C, V)` where `C = end - start`.
  3. Allocate `losses_c` of shape `(C,)` and launch `cross_entropy_fwd_bwd_kernel[(C,)](x_c, t_c, losses_c, V, V, n_valid, ignore_index, BLOCK_V=block_v)`.
  4. Accumulate `total_loss += losses_c.sum()`, write `d_hidden[start:end] = x_c @ weight`, and accumulate `d_weight += x_c.T @ h_c`.
- Return `(total_loss / n_valid, d_hidden, d_weight)`.

## Shapes

| name | shape | dtype |
|---|---|---|
| `hidden` | `(N, D)` | `float32` |
| `weight` | `(V, D)` | `float32` |
| `targets` | `(N,)` | `int64` |
| return `loss` | `()` (0-D scalar) | `float32` |
| return `d_hidden` | `(N, D)` | `float32` |
| return `d_weight` | `(V, D)` | `float32` |

## Toolkit

- `tl.max(x, axis=0)` and `tl.sum(x, axis=0)` reduce a 1-D `BLOCK_V` tile to a scalar.
- `tl.maximum(m, tile_max)` computes elementwise or scalar maximum.
- `tl.exp(x)`, `tl.log(x)`, and `tl.where(cond, a, b)` operate elementwise on Triton blocks and scalars.
- Standard PyTorch matrix multiplication (`@` / `torch.matmul`) is allowed in `fused_linear_cross_entropy` for the chunked linear projections `H_c @ W.T`, `dX_c @ W`, and `dX_c.T @ H_c`.

## Example

Let `N = 3`, `D = 2`, `V = 4`, `chunk_size = 2`, `block_v = 2`, `ignore_index = -100`:

```python
hidden = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
weight = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
targets = [1, -100, 3]
```

There are `n_valid = 2` valid tokens (rows 0 and 2). The wrapper runs two chunks: rows `0..1` (`C = 2`), then row `2` (`C = 1`).

- Row 0 has logits `x_0 = [0.0, 1.0, 0.0, 1.0]` and `target = 1`: $\text{LSE}_0 = \log(2 + 2e) \approx 2.006409$, loss $= 1.006409$, and `dX_0 = [0.067235, -0.317235, 0.067235, 0.182765]`. Multiplying by `weight` gives `d_hidden[0] = [-0.134471, 0.250000]`.
- Row 1 has `target = -100`: loss $= 0.0$, `dX_1 = [0, 0, 0, 0]`, and `d_hidden[1] = [0.0, 0.0]`.
- Row 2 has logits `x_2 = [0.0, 1.0, 1.0, 2.0]` and `target = 3`: $\text{LSE}_2 = 2\log(1 + e) \approx 2.626523$, loss $= 0.626523$, and `d_hidden[2] = [-0.134471, -0.134471]`.
- Mean loss is $(1.006409 + 0.626523) / 2 \approx 0.816466$.

## Constraints

- $1 \le N \le 128$, $1 \le D \le 32$, $1 \le V \le 128$, $1 \le \text{chunk\_size} \le N$, and `block_v` is a power of two in $[2, 64]$.
- Logit magnitudes may reach $\pm 500$, requiring online max stabilization.
- Tolerance against PyTorch autograd (`F.cross_entropy`): `rtol=1e-4`, `atol=1e-4` (`1e-3` on extreme logits).
- **Cost limits:** On `N = 96`, `D = 16`, `V = 96`, `chunk_size = 24`, peak materialized tensor size must be at most `chunk_size * V = 2304` elements (vs `N * V = 9216`), with at least `4` kernel launches and every kernel load offset below `2304`.
- **Forbidden calls:** Do not call `F.cross_entropy`, `F.nll_loss`, `F.softmax`, `F.log_softmax`, `torch.softmax`, `torch.log_softmax`, `torch.logsumexp`, `torch.special.logsumexp`, `nn.CrossEntropyLoss`, `nn.NLLLoss`, or `learnai.kit.ops.softmax`/`log_softmax`.
- **Portability:** Runs locally on CPU via `learnai.kit.tritonshim` and compiles through real Triton on CUDA tensors.

## Why this matters

Large vocabularies (100k to 256k tokens in modern LLMs) make the output head plus cross-entropy the single largest activation memory spike in training. Chunked linear cross-entropy (used in Liger-Kernel and Unsloth) eliminates that multi-gigabyte logit tensor with zero approximation.
