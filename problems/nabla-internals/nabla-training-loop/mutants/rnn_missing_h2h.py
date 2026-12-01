# BUG: omits the recurrent h2h(h) term in RNNLanguageModel.forward.
# ruff: noqa: F821


class RNNLanguageModel:
    def forward(self, tokens, h0):
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        h = h0
        outputs = []
        for step in range(tokens_dd.shape[1]):
            x = self.embed(tokens_dd[:, step])
            h = self.i2h(x).tanh()
            outputs.append(self.head(h))
        return stack(outputs, dim=1), h
