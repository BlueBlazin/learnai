## The idea

Standard training computes `logits = hidden @ weight.T` of shape `(N, V)`, runs `F.cross_entropy(logits, targets)`, and keeps `logits` alive until backward produces `d_logits` of the same shape `(N, V)`. Both tensors scale linearly with vocabulary size `V`, dominating GPU memory on large-vocabulary LLMs.

**Chunking plus in-place backward.** Because cross-entropy operates independently on each token row, and the linear backward equations split additively across sequence chunks $c = 1, \dots, \lceil N / C \rceil$:

$$
\frac{\partial \mathcal{L}}{\partial H_c} = \frac{\partial \mathcal{L}}{\partial X_c} W, \qquad
\frac{\partial \mathcal{L}}{\partial W} = \sum_c \left(\frac{\partial \mathcal{L}}{\partial X_c}\right)^\top H_c
$$

we never need more than one `(C, V)` logit buffer at a time. Better yet, once the Triton kernel computes $\text{LSE}_r$ and the scalar loss $\text{LSE}_r - x_{r, y_r}$ for row `r`, the raw logits $x_{r, v}$ are never needed again. The kernel's second pass overwrites `logits_ptr` **in place** with the exact gradient:

$$
dX_{r, v} = \begin{cases}
\dfrac{\exp(x_{r, v} - \text{LSE}_r) - \mathbb{I}(v = y_r)}{N_{\text{valid}}} & \text{if } y_r \ne \text{ignore\_index} \\[6pt]
0 & \text{if } y_r = \text{ignore\_index}
\end{cases}
$$

Using the **global** count $N_{\text{valid}}$ of non-ignored tokens across all chunks ensures that summing the chunk losses and dividing by $N_{\text{valid}}$ matches `F.cross_entropy(..., reduction="mean")` exactly, even when chunks contain different numbers of ignored tokens.

**Online log-sum-exp across vocabulary tiles.** When `V` exceeds a single Triton block `BLOCK_V`, Pass 1 streams across `V` in `BLOCK_V`-sized tiles maintaining the running maximum `m` and rescaled sum of exponentials `d`. Loading masked tail lanes with `other=float("-inf")` makes `exp(-inf - m_new) = 0.0`, so padded lanes contribute nothing to either `max` or `sum`, and subtracting `m_new` prevents `float32` overflow even on logits of magnitude $\pm 500$.

## Reference solution (PyTorch)

```python
import torch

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
):
    row = tl.program_id(0)
    target = tl.load(targets_ptr + row)
    row_ptr = logits_ptr + row * stride_row

    if target == ignore_index:
        tl.store(losses_ptr + row, 0.0)
        for start in range(0, n_cols, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            tl.store(row_ptr + cols, 0.0, mask=cols < n_cols)
        return

    m = float("-inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        mask = cols < n_cols
        x = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        tile_max = tl.max(x, axis=0)
        m_new = tl.maximum(m, tile_max)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    lse = m + tl.log(d)
    x_target = tl.load(row_ptr + target).to(tl.float32)
    tl.store(losses_ptr + row, lse - x_target)

    inv_n = 1.0 / n_valid
    for start in range(0, n_cols, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        mask = cols < n_cols
        x = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        probs = tl.exp(x - lse)
        grad = tl.where(cols == target, probs - 1.0, probs) * inv_n
        tl.store(row_ptr + cols, grad, mask=mask)


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 32,
    ignore_index: int = -100,
    block_v: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens, _ = hidden.shape
    vocab_size, _ = weight.shape
    w_c = weight.contiguous()
    w_t = w_c.T

    n_valid = int((targets != ignore_index).sum().item())
    d_hidden = torch.zeros_like(hidden)
    d_weight = torch.zeros_like(w_c)
    if n_valid == 0:
        return hidden.new_zeros(()), d_hidden, d_weight

    total_loss = hidden.new_zeros(())
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        h_c = hidden[start:end].contiguous()
        t_c = targets[start:end].contiguous()
        x_c = (h_c @ w_t).contiguous()
        losses_c = torch.empty(end - start, dtype=torch.float32, device=hidden.device)
        cross_entropy_fwd_bwd_kernel[(end - start,)](
            x_c,
            t_c,
            losses_c,
            vocab_size,
            vocab_size,
            n_valid,
            ignore_index,
            BLOCK_V=block_v,
        )
        total_loss = total_loss + losses_c.sum()
        d_hidden[start:end] = x_c @ w_c
        d_weight = d_weight + x_c.T @ h_c

    loss = total_loss / n_valid
    return loss, d_hidden, d_weight
```

## Common mistakes

- **Materializing full `(N, V)` logits (`materializes_full_logits`).** Projecting `hidden @ weight.T` before the kernel gives the right numbers but defeats the memory optimization and exceeds the `chunk_size * V` peak element limit.
- **Dividing by `N` instead of `N_valid` (`divides_by_n_not_n_valid`).** Scaling by total token count understates both the loss and all gradients whenever `ignore_index` tokens are present.
- **Skipping online max subtraction (`naive_exp_no_online_max`).** Accumulating `sum(exp(x))` directly overflows `float32` whenever any logit exceeds `88.7`.
- **Leaving ignored rows unzeroed in `logits_ptr` (`ignores_ignore_index_grad`).** Returning early on `target == ignore_index` without zeroing the row leaves raw logits in `x_c`, corrupting `d_hidden` and `d_weight`.
- **Forgetting the `n_valid == 0` guard (`forgets_zero_valid_guard`).** Dividing by `n_valid = 0` produces `NaN` when every token in a micro-batch is masked out.
- **Calling PyTorch's built-in `cross_entropy` (`uses_builtin`).** Violates the `forbidden` list and bypasses the Triton kernel.

## Complexity

Total FLOPs match standard linear cross-entropy: $2NVD$ for the forward projection plus $4NVD$ for `d_hidden` and `d_weight`, plus $O(NV)$ for online LSE and gradient computation. Peak transient logit memory drops from $O(N \cdot V)$ to $O(C \cdot V)$, a factor of $N / C$ reduction (typically 80% or more on real LLMs).

## In the wild

This exact chunked projection + in-place Triton cross-entropy design is the core of `LigerFusedLinearCrossEntropy` in LinkedIn's Liger-Kernel (arXiv:2410.10989) and Unsloth's chunked cross-entropy loss. Production implementations typically choose `chunk_size` dynamically so `C * V` stays around a few tens of megabytes in GPU HBM. On CPU, `learnai.kit.tritonshim` validates the exact kernel logic and memory bounds; on CUDA, `tl.launch` compiles the unchanged kernel via real Triton.
