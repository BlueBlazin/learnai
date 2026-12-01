## The idea

Training a recurrent model on long sequences combines three pieces that fit together cleanly on top of `Module`, `Optimizer`, and `detach()`:

1. **Global L2 gradient clipping (`clip_grad_norm_`).** Accumulating $\sum_p \|p.\text{grad}\|_2^2$ across all parameters before taking the square root computes the L2 norm of the full parameter gradient vector. Multiplying every gradient tensor in place by $\min(\text{max\_norm} / (\text{total\_norm} + \varepsilon), 1.0)$ bounds step length without changing the direction of descent, and returning the pre-clip norm lets training logs monitor gradient spikes.
2. **Modular recurrent model (`RNNLanguageModel`).** Replacing the raw parameter dict of earlier lessons with `Embedding` and `Linear` submodules lets `model.parameters()` collect every weight automatically, while `h2h` with `bias=False` avoids duplicating the hidden bias already owned by `i2h`.
3. **Truncated BPTT (`train_truncated_bptt`).** Carrying `h = h.detach()` across chunk boundaries separates the **forward context window** (which spans the whole stream) from the **backward graph depth** (which stays bounded to one chunk of length $T$). Detaching also prevents chunk $k$'s `backward()` from touching chunk $k - 1$'s freed activations or post-step mutated parameter versions.

## Reference solution (Python)

```python
def clip_grad_norm_(parameters, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = 0.0
    for g in grads:
        total_sq += (g.data * g.data).sum().item()
    total_norm = math.sqrt(total_sq)
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for g in grads:
            g.data.mul_(clip_coef)
    return total_norm


class RNNLanguageModel(Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        rng = generator if generator is not None else random.Random(0)
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.embed = Embedding(vocab_size, embed_dim, generator=rng, dtype=dtype, device=device)
        self.i2h = Linear(embed_dim, hidden_dim, bias=True, generator=rng, dtype=dtype, device=device)
        self.h2h = Linear(
            hidden_dim, hidden_dim, bias=False, generator=rng, dtype=dtype, device=device
        )
        self.head = Linear(
            hidden_dim, vocab_size, bias=True, generator=rng, dtype=dtype, device=device
        )

    def forward(self, tokens, h0):
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        h = h0
        outputs = []
        for step in range(tokens_dd.shape[1]):
            x = self.embed(tokens_dd[:, step])
            h = (self.i2h(x) + self.h2h(h)).tanh()
            outputs.append(self.head(h))
        return stack(outputs, dim=1), h


def train_truncated_bptt(
    model,
    chunks,
    optimizer,
    *,
    max_grad_norm=5.0,
    dtype=dd.float64,
    device=None,
):
    losses = []
    h = None
    for tokens, targets in chunks:
        tokens_dd = tokens.data if isinstance(tokens, Tensor) else tokens
        B = tokens_dd.shape[0]
        if h is None:
            h = zeros((B, model.hidden_dim), dtype=dtype, device=device)
        else:
            h = h.detach()
        optimizer.zero_grad()
        logits, h = model(tokens_dd, h)
        loss = cross_entropy(logits, targets)
        losses.append(loss.item())
        loss.backward()
        if max_grad_norm is not None:
            clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    return losses, h.detach() if h is not None else None
```

## Common mistakes

- **Clipping each parameter by its individual norm** (`clip_per_param_norm`): leaves small-norm layers unscaled while shrinking large-norm layers, rotating the overall gradient direction.
- **Scaling gradients even when `clip_coef >= 1.0`** (`clip_amplifies_small_grad`): amplifies gradients whose norm is already below `max_norm`.
- **Returning the post-clip norm instead of the pre-clip norm** (`clip_returns_post_clip_norm`): hides gradient spikes from callers and disagrees with PyTorch.
- **Iterating `parameters` twice without converting to a list** (`clip_exhausts_generator`): works on lists but silently skips scaling when given a generator.
- **Stacking step logits along `dim=0`** (`rnn_stacks_wrong_dim`): produces `(T, B, V)` instead of `(B, T, V)`.
- **Dropping the recurrent `h2h(h)` connection in `RNNLanguageModel.forward`** (`rnn_missing_h2h`): turns the RNN into a memoryless token-by-token MLP.
- **Forgetting `h.detach()` between chunks in `train_truncated_bptt`** (`tbptt_no_detach`): attempts to backpropagate into the previous chunk's freed and mutated graph on chunk 2, raising `RuntimeError`.
- **Resetting `h` to zeros on every chunk** (`tbptt_resets_hidden_every_chunk`): destroys hidden-state continuity across chunks, changing forward logits and losses from chunk 2 onward.
- **Ignoring `max_grad_norm` in `train_truncated_bptt`** (`tbptt_skips_clipping`): lets large gradients pass unclipped into the optimizer.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

`clip_grad_norm_` makes two linear passes over all $N$ gradient elements ($O(N)$ time, $O(1)$ extra tensor memory). Each chunk of `train_truncated_bptt` runs $T$ forward and $T$ backward RNN steps, so peak activation memory stays $O(T \cdot B \cdot H)$ regardless of the number of chunks.

## In the wild

In PyTorch 2.15, **`torch/nn/utils/clip_grad.py`** splits global clipping into two `@_no_grad` helpers called by `clip_grad_norm_`:

- **`_get_total_norm`** groups gradients by `(device, dtype)`, computes per-tensor p-norms via `torch._foreach_norm` (supporting any `norm_type` including `inf`), and reduces the stacked norms with `torch.linalg.vector_norm`. It also converts generators with `list(parameters)` so they are not exhausted.
- **`_clip_grads_with_norm_`** computes `clip_coef = max_norm / (total_norm + 1e-6)` and clamps it with `torch.clamp(clip_coef, max=1.0)`, then multiplies unconditionally via `torch._foreach_mul_`. As its inline comment notes, multiplying unconditionally by a clamped tensor avoids a Python `if clip_coef < 1:` branch that would force a GPU-to-CPU synchronization stall on every step. Note one intentional difference: `nabla`'s `clip_grad_norm_` rejects `max_norm < 0` with `ValueError`, whereas PyTorch 2.15 accepts negative `max_norm`.
