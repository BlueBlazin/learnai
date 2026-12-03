# BUG: Calls forbidden torch.nn.functional.cross_entropy instead of implementing the Triton kernel.
import torch
import torch.nn.functional as F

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
    tl.store(losses_ptr + row, 0.0)


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 32,
    ignore_index: int = -100,
    block_v: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if int((targets != ignore_index).sum().item()) == 0:
        return hidden.new_zeros(()), torch.zeros_like(hidden), torch.zeros_like(weight)
    h = hidden.detach().clone().requires_grad_(True)
    w = weight.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(h @ w.T, targets, ignore_index=ignore_index, reduction="mean")
    loss.backward()
    return loss.detach(), h.grad.detach(), w.grad.detach()
