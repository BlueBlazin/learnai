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

    # Pass 1: online log-sum-exp across vocabulary tiles.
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

    # Pass 2: overwrite logits row in place with (softmax(x) - one_hot(y)) / n_valid.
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
        # Transient (C, V) chunk logits, overwritten in place with dX_c by the kernel.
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
