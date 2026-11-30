# BUG: rnn_language_model_logits omits the recurrent term h @ U, making each step independent of previous state.
# ruff: noqa: F821


def rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0):
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]
        h = (x @ W + b).tanh()
        steps.append(h @ V + c)
    return stack(steps, 1)
