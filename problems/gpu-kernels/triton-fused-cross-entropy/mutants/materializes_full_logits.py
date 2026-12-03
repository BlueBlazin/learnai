# BUG: Materializes the full (N, V) logit matrix before launching the Triton kernel, exceeding the O(C * V) peak element limit.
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
    h_c = hidden.contiguous()
    t_c = targets.contiguous()

    n_valid = int((t_c != ignore_index).sum().item())
    if n_valid == 0:
        return hidden.new_zeros(()), torch.zeros_like(hidden), torch.zeros_like(w_c)

    # Bug: allocates full (N, V) logits all at once instead of chunking.
    full_logits = (h_c @ w_c.T).contiguous()
    losses = torch.empty(n_tokens, dtype=torch.float32, device=hidden.device)
    cross_entropy_fwd_bwd_kernel[(n_tokens,)](
        full_logits,
        t_c,
        losses,
        vocab_size,
        vocab_size,
        n_valid,
        ignore_index,
        BLOCK_V=block_v,
    )
    loss = losses.sum() / n_valid
    d_hidden = full_logits @ w_c
    d_weight = full_logits.T @ h_c
    return loss, d_hidden, d_weight
