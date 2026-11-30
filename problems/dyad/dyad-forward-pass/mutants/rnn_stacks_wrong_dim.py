# BUG: rnn_language_model_logits stacks step logits along axis 0 (shape (T, B, vocab)) instead of axis 1 (shape (B, T, vocab)).
# ruff: noqa: F821


def rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0):
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]
        h = (x @ W + h @ U + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, 0)
