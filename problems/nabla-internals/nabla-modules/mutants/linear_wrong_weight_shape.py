# BUG: Linear stores weight as (in_features, out_features) instead of (out_features, in_features).
# ruff: noqa: F821


class Linear(Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(in_features)
        w_vals = [rng.uniform(-bound, bound) for _ in range(out_features * in_features)]
        self.weight = Parameter(
            dd.tensor(w_vals, dtype=dtype, device=device).reshape(in_features, out_features)
        )
        if bias:
            b_vals = [rng.uniform(-bound, bound) for _ in range(out_features)]
            self.bias = Parameter(dd.tensor(b_vals, dtype=dtype, device=device))
        else:
            self.bias = None

    def forward(self, x):
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out
