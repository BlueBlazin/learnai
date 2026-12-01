# BUG: train_rnn_sgd rebinds params[k] = p - p.grad * lr, turning parameters into non-leaves and breaking step 2.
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
        losses.append(loss.item())
        loss.backward()
        for k, p in list(params.items()):
            params[k] = p - p.grad * lr
    return losses
