# BUG: rnn_language_model_logits omits tanh on the recurrent hidden state.
# ruff: noqa: F821


def rnn_language_model_logits(embedding, W, U, b, V, c, tokens, h0):
    h = h0
    steps = []
    for step in range(tokens.shape[1]):
        x = embedding[tokens[:, step]]
        h = x @ W + h @ U + b
        steps.append(h @ V + c)
    return stack(steps, 1)
