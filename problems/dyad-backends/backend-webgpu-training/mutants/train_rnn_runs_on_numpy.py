# BUG: train_rnn_on_device ignores device and runs training on "numpy" instead of "webgpu".
# ruff: noqa: F821


def train_rnn_on_device(
    sequence,
    vocab_size,
    embed_dim=8,
    hidden_dim=16,
    *,
    steps=25,
    lr=0.08,
    max_grad_norm=5.0,
    seed=0,
    device="webgpu",
):
    dev = dd.device("numpy")
    rng = random.Random(seed)
    model = nb.RNNLanguageModel(
        vocab_size, embed_dim, hidden_dim, generator=rng, dtype=dd.float32, device=dev
    )
    opt = nb.Adam(model.parameters(), lr=lr)
    tokens = dd.tensor([sequence[:-1]], dtype=dd.int64, device=dev)
    targets = dd.tensor([sequence[1:]], dtype=dd.int64, device=dev)
    chunks = [(tokens, targets)] * steps
    losses, _ = nb.train_truncated_bptt(
        model, chunks, opt, max_grad_norm=max_grad_norm, dtype=dd.float32, device=dev
    )
    return model, losses
