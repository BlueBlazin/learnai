## The idea

This milestone proves the core promise of reverse-mode automatic differentiation: complex recurrent cells (`GRUCell` and `LSTMCell`) require **only** their forward equations as `Module` subclasses. Every matmul, bias broadcast, `chunk` split, `sigmoid`, `tanh`, and elementwise gate product builds the backward graph automatically, so `loss.backward()`, `clip_grad_norm_`, and `Adam.step()` train both architectures with zero manual backward code.

1. **`GRUCell`** packs three gates `[r, z, n]` into `weight_ih` `(3H, D)`, `weight_hh` `(3H, H)`, and optional `bias_ih` / `bias_hh` `(3H,)`. Keeping `gi = x @ weight_ih.mT + bias_ih` and `gh = hx @ weight_hh.mT + bias_hh` separate until after `chunk(3, dim=1)` lets PyTorch apply the reset gate $r$ to the entire hidden new-gate branch $h_n$ (`i_n + r * h_n`) before `tanh`, and then interpolate `h_next = (1.0 - z) * n + z * hx`.
2. **`LSTMCell`** packs four gates `[i, f, g, o]` into `weight_ih` `(4H, D)`, `weight_hh` `(4H, H)`, and optional `bias_ih` / `bias_hh` `(4H,)`. Because all four gates use the unweighted sum of input and hidden projections, one combined `gates` tensor can be split with `chunk(4, dim=1)`, updating the additive cell highway $c' = f \odot c + i \odot g$ and hidden state $h' = o \odot \tanh(c')$.
3. **`train_gated_lm`** composes `Embedding`, `GRUCell` or `LSTMCell`, `Linear`, `Adam`, `cross_entropy`, and `clip_grad_norm_` into a unified sequence trainer where switching between a GRU and an LSTM only changes the cell module and whether the recurrent state is `h` or `(h, c)`.

## Reference solution (Python)

```python
class GRUCell(Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(hidden_size)
        self.weight_ih = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(3 * hidden_size * input_size)],
                dtype=dtype,
                device=device,
            ).reshape(3 * hidden_size, input_size)
        )
        self.weight_hh = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(3 * hidden_size * hidden_size)],
                dtype=dtype,
                device=device,
            ).reshape(3 * hidden_size, hidden_size)
        )
        if bias:
            self.bias_ih = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(3 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
            self.bias_hh = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(3 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, x, hx=None):
        if hx is None:
            hx = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        gi = x @ self.weight_ih.mT
        gh = hx @ self.weight_hh.mT
        if self.bias_ih is not None:
            gi = gi + self.bias_ih
        if self.bias_hh is not None:
            gh = gh + self.bias_hh
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = (i_r + h_r).sigmoid()
        z = (i_z + h_z).sigmoid()
        n = (i_n + r * h_n).tanh()
        return (1.0 - z) * n + z * hx


class LSTMCell(Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(hidden_size)
        self.weight_ih = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(4 * hidden_size * input_size)],
                dtype=dtype,
                device=device,
            ).reshape(4 * hidden_size, input_size)
        )
        self.weight_hh = Parameter(
            dd.tensor(
                [rng.uniform(-bound, bound) for _ in range(4 * hidden_size * hidden_size)],
                dtype=dtype,
                device=device,
            ).reshape(4 * hidden_size, hidden_size)
        )
        if bias:
            self.bias_ih = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(4 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
            self.bias_hh = Parameter(
                dd.tensor(
                    [rng.uniform(-bound, bound) for _ in range(4 * hidden_size)],
                    dtype=dtype,
                    device=device,
                )
            )
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, x, hx=None):
        if hx is None:
            h = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
            c = zeros((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        else:
            h, c = hx
        gates = x @ self.weight_ih.mT + h @ self.weight_hh.mT
        if self.bias_ih is not None:
            gates = gates + self.bias_ih
        if self.bias_hh is not None:
            gates = gates + self.bias_hh
        a_i, a_f, a_g, a_o = gates.chunk(4, dim=1)
        i = a_i.sigmoid()
        f = a_f.sigmoid()
        g = a_g.tanh()
        o = a_o.sigmoid()
        c_next = f * c + i * g
        h_next = o * c_next.tanh()
        return h_next, c_next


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
        opt.zero_grad()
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
```

## Common mistakes

- **Swapping GRU gate order (`[z, r, n]` instead of `[r, z, n]`)** (`gru_wrong_gate_order`): mismatches PyTorch's packed weight layout on both forward outputs and gradients.
- **Flipping the GRU interpolation (`z * n + (1 - z) * hx`)** (`gru_flipped_update_interp`): swaps how much of the old hidden state versus the new candidate is kept.
- **Applying the reset gate before `weight_hh` (`(r * hx) @ W_hn^T`)** (`gru_reset_before_matmul`): implements the older Cho et al. (2014) formula instead of PyTorch's `r * (hx @ W_hn^T + b_hn)`.
- **Omitting `bias_hh` in `GRUCell.forward` or `LSTMCell.forward`** (`gru_forgets_bias_hh`, `lstm_forgets_bias_hh`): drops half of the learned gate biases and leaves `bias_hh.grad` as `None`.
- **Swapping LSTM gate order (`[i, g, f, o]` instead of `[i, f, g, o]`)** (`lstm_wrong_gate_order`): applies `tanh` to the forget gate and `sigmoid` to the candidate gate.
- **Omitting `tanh` on `c_next` in `LSTMCell.forward` (`h_next = o * c_next`)** (`lstm_h_without_tanh`): leaves hidden states unbounded and diverges from `nn.LSTMCell`.
- **Using `sigmoid` instead of `tanh` on the LSTM candidate gate `g`** (`lstm_g_uses_sigmoid`): restricts candidate updates to $(0, 1)$, preventing the cell state from decreasing via input writes.
- **Forgetting `opt.zero_grad()` inside `train_gated_lm`** (`train_gated_no_zero_grad`): accumulates gradients across steps and diverges from Adam's true trajectory.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

One step of `GRUCell` costs $O(B \cdot (3HD + 3H^2))$ multiply-adds; one step of `LSTMCell` costs $O(B \cdot (4HD + 4H^2))$. Unrolling over $T$ steps in `train_gated_lm` uses $O(T \cdot B \cdot H)$ activation memory during forward and backward.

## In the wild

In PyTorch 2.15, **`torch/nn/modules/rnn.py`** defines `RNNCellBase`, `LSTMCell`, and `GRUCell`:

- **`RNNCellBase.__init__` and `reset_parameters`** allocate `weight_ih` `(num_chunks * hidden_size, input_size)`, `weight_hh` `(num_chunks * hidden_size, hidden_size)`, and separate `bias_ih` / `bias_hh` (`num_chunks = 3` for GRU, `4` for LSTM), initializing every parameter uniformly in `[-1 / sqrt(hidden_size), 1 / sqrt(hidden_size)]`.
- **`GRUCell.forward` and `LSTMCell.forward`** also accept unbatched 1D inputs `(input_size,)` by unsqueezing axis `0` before calling fused C++/CUDA kernels (`_VF.gru_cell` and `_VF.lstm_cell`) and squeezing axis `0` on return, whereas `nabla`'s cells focus on 2D batched `(B, D)` inputs.
- PyTorch's `GRU` docstring explicitly documents why PyTorch computes `n = tanh(W_in x + b_in + r * (W_hn h + b_hn))` instead of `W_hn (r * h) + b_hn`: multiplying `r` after `W_hn h + b_hn` allows all three hidden-gate projections to fuse into a single GEMM call (`hx @ weight_hh.T`).
