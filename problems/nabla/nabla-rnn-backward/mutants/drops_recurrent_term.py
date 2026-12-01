# BUG: rnn_forward drops the h @ U recurrent term, turning the RNN into a memoryless per-token MLP.
# ruff: noqa: F821


def rnn_forward(tokens, h0, params):
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    E, W, U, b, V, c = (params[k] for k in ("E", "W", "U", "b", "V", "c"))
    _ = U
    h = h0
    steps = []
    for step in range(tokens_dd.shape[1]):
        x = E[tokens_dd[:, step]]
        h = (x @ W + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, dim=1), h
