# BUG: stacks step logits along dim=0 producing (T, B, V) instead of (B, T, V).
# ruff: noqa: F821


class RNNLanguageModel:
    def forward(self, tokens, h0):
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        h = h0
        outputs = []
        for step in range(tokens_dd.shape[1]):
            x = self.embed(tokens_dd[:, step])
            h = (self.i2h(x) + self.h2h(h)).tanh()
            outputs.append(self.head(h))
        return stack(outputs, dim=0), h
