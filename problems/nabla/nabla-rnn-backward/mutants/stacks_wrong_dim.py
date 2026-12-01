# BUG: rnn_forward stacks step logits along dim=0 instead of dim=1, returning (T, B, V) instead of (B, T, V).
# ruff: noqa: F821


def rnn_forward(tokens, h0, params):
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    E, W, U, b, V, c = (params[k] for k in ("E", "W", "U", "b", "V", "c"))
    h = h0
    steps = []
    for step in range(tokens_dd.shape[1]):
        x = E[tokens_dd[:, step]]
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, dim=0), h
