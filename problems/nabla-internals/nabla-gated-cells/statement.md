After this lesson your library builds and trains full GRU and LSTM language models (`GRUCell`, `LSTMCell`, and `train_gated_lm`) from forward-only code, with zero hand-written backward equations, matching PyTorch 2.15 on every forward output and gradient. This is the final milestone of `nabla-internals` and of the entire `nabla` autodiff chain.

## What is already in your file

Your complete engine and training stack are already in place:

- Autodiff core: `Tensor`, `Parameter`, `zeros`, `stack`, `cross_entropy`, `Tensor.chunk`, `.sigmoid()`, `.tanh()`, `@`, `.mT`, `+`, `-`, `*`, `backward()`, and `gradcheck`.
- Training stack: `Module`, `Linear`, `Embedding`, `Adam`, and `clip_grad_norm_`.

Search the file for `# ---- nabla-gated-cells ----`: your three stubs (`GRUCell`, `LSTMCell`, and `train_gated_lm`) sit at the bottom of the file.

## Mental model

In `backprop-by-hand`, deriving one LSTM cell backward pass meant tracking four gate pre-activations, two state gradients (`dh`, `dc`), and careful Jacobian products. With your finished `nabla` engine, both `GRUCell` and `LSTMCell` are pure forward `Module` subclasses: every gate matmul, `chunk`, `sigmoid`, `tanh`, elementwise product, and addition records its own backward node automatically, and `Engine._run_ready_queue` differentiates through arbitrary sequence lengths with zero new backward code.

![Side-by-side gate dataflow for GRUCell and LSTMCell matching PyTorch 2.15.](assets/gru-vs-lstm.svg)

Two PyTorch 2.15 conventions matter closely when matching `nn.GRUCell` and `nn.LSTMCell` bit for bit:

1. **Packed gate order and separate biases.** PyTorch packs all gate projections into a single `weight_ih` and `weight_hh` (plus separate `bias_ih` and `bias_hh`, both initialized uniformly on $[-1/\sqrt{H}, 1/\sqrt{H}]$):
   - `GRUCell` uses 3 chunks in `[r, z, n]` order (reset, update, new).
   - `LSTMCell` uses 4 chunks in `[i, f, g, o]` order (input, forget, cell candidate, output).
2. **PyTorch's GRU reset placement and interpolation sign.** For efficiency, PyTorch computes $g_h = h W_{hh}^T + b_{hh}$ in one matmul and multiplies the reset gate $r$ **after** the linear projection, $n = \tanh(i_n + r \odot h_n)$, rather than multiplying $r \odot h$ before $W_{hh}$. And its update interpolation puts $(1 - z)$ on the new candidate $n$ and $z$ on the old state $h$: $h' = (1 - z) \odot n + z \odot h$.

> [!CHECK Why does `GRUCell` compute `gi` and `gh` separately before chunking into three parts, whereas `LSTMCell` can add `x @ weight_ih.mT + h @ weight_hh.mT + bias_ih + bias_hh` into one tensor before chunking into four parts?]
> In `LSTMCell`, all four gates depend strictly on the sum of the input and hidden projections, so adding them before `chunk(4, dim=1)` is mathematically identical. In `GRUCell`, the new gate $n = \tanh(i_n + r \odot h_n)$ scales only the hidden branch $h_n$ (including $b_{hn}$) by $r$, not $i_n$, so `gi` and `gh` must remain separate until after chunking into `(i_r, i_z, i_n)` and `(h_r, h_z, h_n)`.

## Specification

Write `GRUCell`, `LSTMCell`, and `train_gated_lm`.

```python
class GRUCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, *, generator=None, dtype=dd.float64, device=None): ...
    def forward(self, x, hx=None): ...

class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, *, generator=None, dtype=dd.float64, device=None): ...
    def forward(self, x, hx=None): ...

def train_gated_lm(
    cell_type, vocab_size, embed_dim, hidden_dim, tokens, targets, *,
    steps, lr=0.05, max_grad_norm=5.0, generator=None, dtype=dd.float64, device=None,
): ...
```

### `GRUCell(Module)`

- `__init__(self, input_size, hidden_size, bias=True, *, generator=None, dtype=dd.float64, device=None)`:
  - Calls `super().__init__()`, stores `self.input_size` and `self.hidden_size`, and draws weights and optional biases uniformly from $[-1/\sqrt{H}, 1/\sqrt{H}]$ using `rng = generator if generator is not None else random.Random(0)` in this exact order:
    1. `self.weight_ih`: `Parameter` of shape `(3 * hidden_size, input_size)`
    2. `self.weight_hh`: `Parameter` of shape `(3 * hidden_size, hidden_size)`
    3. If `bias` is true, `self.bias_ih` and `self.bias_hh`, each a `Parameter` of shape `(3 * hidden_size,)`; otherwise both are `None`.
- `forward(self, x, hx=None)`:
  - `x` has shape `(B, D)`. If `hx is None`, initialize `hx` to zeros of shape `(B, H)` matching `x.dtype` and `x.device`.
  - Compute input and hidden projections `gi = x @ weight_ih.mT (+ bias_ih)` and `gh = hx @ weight_hh.mT (+ bias_hh)`, split each along `dim=1` into 3 chunks `(i_r, i_z, i_n)` and `(h_r, h_z, h_n)`, and return $h'$ of shape `(B, H)`:
    $$r = \sigma(i_r + h_r), \quad z = \sigma(i_z + h_z), \quad n = \tanh(i_n + r \odot h_n), \quad h' = (1 - z) \odot n + z \odot h.$$

### `LSTMCell(Module)`

- `__init__(self, input_size, hidden_size, bias=True, *, generator=None, dtype=dd.float64, device=None)`:
  - Calls `super().__init__()`, stores `self.input_size` and `self.hidden_size`, and draws weights and optional biases uniformly from $[-1/\sqrt{H}, 1/\sqrt{H}]$ using `rng = generator if generator is not None else random.Random(0)` in this exact order:
    1. `self.weight_ih`: `Parameter` of shape `(4 * hidden_size, input_size)`
    2. `self.weight_hh`: `Parameter` of shape `(4 * hidden_size, hidden_size)`
    3. If `bias` is true, `self.bias_ih` and `self.bias_hh`, each a `Parameter` of shape `(4 * hidden_size,)`; otherwise both are `None`.
- `forward(self, x, hx=None)`:
  - `x` has shape `(B, D)`. If `hx is None`, initialize both `h` and `c` to zeros of shape `(B, H)` matching `x.dtype` and `x.device`; otherwise unpack `h, c = hx`.
  - Compute combined pre-activations `gates = x @ weight_ih.mT + h @ weight_hh.mT (+ bias_ih + bias_hh)`, split along `dim=1` into 4 chunks `(a_i, a_f, a_g, a_o)`, and return `(h_next, c_next)`, each of shape `(B, H)`:
    $$i = \sigma(a_i), \quad f = \sigma(a_f), \quad g = \tanh(a_g), \quad o = \sigma(a_o), \quad c' = f \odot c + i \odot g, \quad h' = o \odot \tanh(c').$$

### `train_gated_lm(...)`

- Validates `cell_type in ("gru", "lstm")`, raising `ValueError` otherwise.
- Shares one `rng = generator if generator is not None else random.Random(0)` across three modules created in order: `Embedding(vocab_size, embed_dim, ...)`, `GRUCell` or `LSTMCell(embed_dim, hidden_dim, ...)`, and `Linear(hidden_dim, vocab_size, ...)`.
- Creates `Adam(params, lr=lr)` over `embed.parameters() + cell.parameters() + head.parameters()`.
- Accepts `tokens` and `targets` of shape `(B, T)` (`nabla.Tensor` or `dd.Tensor`).
- Runs `steps` iterations. On each iteration: clears gradients with `opt.zero_grad()`, initializes zero state of shape `(B, hidden_dim)` (or a pair of zeros for `"lstm"`) on `dtype`/`device`, unrolls across `t = 0..T - 1` feeding `embed(tokens[:, t])` into `cell` and projecting `h` through `head`, stacks logits along `dim=1` to `(B, T, V)`, computes `loss = cross_entropy(logits, targets)`, records pre-update `loss.item()`, calls `loss.backward()`, clips with `clip_grad_norm_(params, max_grad_norm)` when `max_grad_norm is not None`, and calls `opt.step()`.
- Returns `((embed, cell, head), losses)`.

## Verification

Check your implementation on distinct dimensions (`B = 2, D = 3, H = 4`, float64) with `x = [[0.5, -0.3, 0.8], [-0.2, 0.7, -0.4]]`, `h = [[0.1, -0.2, 0.3, -0.1], [0.4, 0.0, -0.5, 0.2]]`, and `c = [[-0.3, 0.2, 0.1, 0.5], [-0.1, 0.4, -0.2, 0.3]]` (all verified against PyTorch 2.15):

| scenario | expected output and gradient norms |
|---|---|
| `GRUCell(3, 4, generator=Random(21))`; `y = gru(x, h); (y**2).sum().backward()` | `y[0] ≈ [0.27889, -0.05483, 0.13234, -0.27307]`; norms `dx: 0.144935`, `dh: 0.654340`, `dW_ih: 0.302599`, `dW_hh: 0.153027` |
| `LSTMCell(3, 4, generator=Random(29))`; `hn, cn = lstm(x, (h, c)); ((hn**2).sum() + (cn*0.5).sum()).backward()` | `hn[0] ≈ [0.03718, 0.05914, 0.01925, 0.00627]`, `cn[0] ≈ [0.13912, 0.09754, 0.06550, 0.01029]`; norms `dx: 0.137061`, `dh: 0.474515`, `dc: 0.813821` |
| `train_gated_lm("gru", 4, 4, 6, [[0,1,2,3]], [[1,2,3,0]], steps=20, lr=0.08, generator=Random(5))` | loss drops from `1.466321` to `0.007094` |
| `train_gated_lm("lstm", 4, 4, 6, [[0,1,2,3]], [[1,2,3,0]], steps=20, lr=0.08, generator=Random(5))` | loss drops from `1.383023` to `0.025404` |

## Constraints

- `GRUCell` and `LSTMCell` forward outputs and all gradients (`x`, `hx`, `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`, with `bias=True`/`False` and `hx=None`/provided) are compared against PyTorch 2.15 (`nn.GRUCell`, `nn.LSTMCell`) in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- `train_gated_lm` is compared step for step against PyTorch 2.15 for both `"gru"` and `"lstm"`, and must drive loss down cleanly on a sequence with repeated tokens.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

This milestone completes your reverse-mode autodiff engine: adding a GRU or an LSTM takes only a few dozen lines of forward `Module` code, and every derivative, gradient clip, and Adam update works immediately with zero hand-derived backward code.
