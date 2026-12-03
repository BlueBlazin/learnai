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
    """Per-token online LSE cross-entropy forward and in-place dX_c backward kernel.

    logits_ptr: contiguous float32 buffer of shape (C, V), overwritten in place with dX_c.
    targets_ptr: contiguous integer buffer of shape (C,).
    losses_ptr: contiguous float32 buffer of shape (C,) receiving unscaled per-token NLL
        loss (0.0 for ignored tokens).
    stride_row: element stride between rows of logits (V for contiguous buffers).
    n_cols: vocabulary size V.
    n_valid: total non-ignored token count across the full sequence (>= 1).
    ignore_index: target value excluded from loss and gradients.
    BLOCK_V: compile-time power-of-two vocabulary tile size.
    Launched on a 1-D grid of (C,).
    """
    row = tl.program_id(0)
    # TODO: handle ignore_index, compute online LSE across BLOCK_V tiles, store loss,
    # and overwrite logits_ptr in place with (exp(x - lse) - I(v == y)) / n_valid.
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
    """Chunked linear projection + Triton cross-entropy forward and backward.

    hidden: float32 tensor of shape (N, D).
    weight: float32 tensor of shape (V, D).
    targets: integer tensor of shape (N,).
    Returns (loss, d_hidden, d_weight) with shapes (), (N, D), and (V, D).
    """
    raise NotImplementedError
