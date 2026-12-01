# BUG: forgets opt.zero_grad() inside train_gated_lm, accumulating stale gradients across steps.
# ruff: noqa: F821


def train_gated_lm(
    cell_type,
    vocab_size,
    embed_dim,
    hidden_dim,
    tokens,
    targets,
    *,
    steps,
    lr=0.05,
    max_grad_norm=5.0,
    generator=None,
    dtype=dd.float64,
    device=None,
):
    if cell_type not in ("gru", "lstm"):
        raise ValueError(f"cell_type must be 'gru' or 'lstm', got {cell_type!r}")
    rng = generator if generator is not None else random.Random(0)
    embed = Embedding(vocab_size, embed_dim, generator=rng, dtype=dtype, device=device)
    cell = (
        GRUCell(embed_dim, hidden_dim, generator=rng, dtype=dtype, device=device)
        if cell_type == "gru"
        else LSTMCell(embed_dim, hidden_dim, generator=rng, dtype=dtype, device=device)
    )
    head = Linear(hidden_dim, vocab_size, generator=rng, dtype=dtype, device=device)
    params = embed.parameters() + cell.parameters() + head.parameters()
    opt = Adam(params, lr=lr)
    tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
    B, T = tokens_dd.shape
    losses = []
    for _ in range(steps):
        state = (
            zeros((B, hidden_dim), dtype=dtype, device=device)
            if cell_type == "gru"
            else (
                zeros((B, hidden_dim), dtype=dtype, device=device),
                zeros((B, hidden_dim), dtype=dtype, device=device),
            )
        )
        step_logits = []
        for t in range(T):
            x = embed(tokens_dd[:, t])
            state = cell(x, state)
            h = state if cell_type == "gru" else state[0]
            step_logits.append(head(h))
        logits = stack(step_logits, dim=1)
        loss = cross_entropy(logits, targets)
        losses.append(loss.item())
        loss.backward()
        if max_grad_norm is not None:
            clip_grad_norm_(params, max_grad_norm)
        opt.step()
    return (embed, cell, head), losses
