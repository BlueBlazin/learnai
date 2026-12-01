# BUG: skips clip_grad_norm_ even when max_grad_norm is provided.
# ruff: noqa: F821


def train_truncated_bptt(
    model,
    chunks,
    optimizer,
    *,
    max_grad_norm=5.0,
    dtype=dd.float64,
    device=None,
):
    losses = []
    h = None
    for tokens, targets in chunks:
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        B = tokens_dd.shape[0]
        if h is None:
            h = zeros((B, model.hidden_dim), dtype=dtype, device=device)
        else:
            h = h.detach()
        optimizer.zero_grad()
        logits, h = model(tokens_dd, h)
        loss = cross_entropy(logits, targets)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return losses, h.detach() if h is not None else None
