# BUG: train_rnn_sgd records the post-update loss instead of the pre-update loss on each step.
# ruff: noqa: F821


def train_rnn_sgd(params, tokens, targets, *, steps, lr=0.1):
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    B = tokens_dd.shape[0]
    H = params["U"].shape[0]
    dtype = params["U"].dtype
    device = params["U"].device
    losses = []
    for _ in range(steps):
        for p in params.values():
            p.grad = None
        h0 = zeros((B, H), dtype=dtype, device=device)
        loss, _ = rnn_loss(tokens_dd, targets, h0, params)
        loss.backward()
        for p in params.values():
            p.data.sub_(p.grad.data * lr)
        post_loss, _ = rnn_loss(tokens_dd, targets, zeros((B, H), dtype=dtype, device=device), params)
        losses.append(post_loss.item())
    return losses
