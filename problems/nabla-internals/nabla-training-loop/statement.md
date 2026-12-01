After this lesson your library can train recurrent language models over long, chunked token streams using global-norm gradient clipping (`clip_grad_norm_`), a modular `RNNLanguageModel`, and truncated backpropagation through time (`train_truncated_bptt`). This is the third lesson of the training stack and gated cells group.

## What is already in your file

Your file already defines:

- `Tensor.detach()`, `zeros`, `stack`, and `cross_entropy`.
- `Module`, `Linear`, and `Embedding` (with `parameters()`, `generator`, `dtype`, `device`).
- `Optimizer`, `SGD`, and `Adam` (with `zero_grad()` and in-place `step()`).
- Storage version counters and eager variable release (`retain_graph=False`), which catch accidental backward passes across already-stepped chunks.

Search the file for `# ---- nabla-training-loop ----`: your three stubs (`clip_grad_norm_`, `RNNLanguageModel`, and `train_truncated_bptt`) sit at the end of the file.

## Mental model

Training a recurrent network over a long document faces two classic failures: **unbounded memory and stale graphs** across time, and **exploding gradients** from repeated matrix multiplication.

1. **Global L2 gradient clipping (`clip_grad_norm_`).** Treat all non-`None` parameter gradients as one concatenated vector $g = [g^{(1)}, g^{(2)}, \dots, g^{(K)}]$ with global Euclidean norm
   $$\|g\|_2 = \sqrt{\sum_{k=1}^{K} \sum_{j} \left(g^{(k)}_j\right)^2}.$$
   Scaling **every** gradient tensor in place by the single shared factor $\min\!\left(\frac{\text{max\_norm}}{\|g\|_2 + \varepsilon},\; 1\right)$ caps the step size while preserving the exact direction of the joint gradient vector. Clipping each parameter by its own norm would distort the relative magnitude of different layers (for example shrinking a recurrent weight gradient while leaving an embedding gradient unscaled).
2. **Truncated BPTT via `h.detach()`.** Processing a long stream in chunks of length $T$ keeps memory and backward depth bounded at $O(T)$. At each chunk boundary, calling `h = h.detach()` preserves the **forward** hidden-state values so context persists across chunks, while cutting the **backward** `grad_fn` edge so `loss.backward()` stops at the start of the current chunk.

![Forward hidden state carries across chunks through detach() while backward gradients stop at the boundary.](assets/truncated-bptt.svg)

3. **Why omitting `h.detach()` crashes immediately in `nabla`.** After chunk 1 finishes `loss.backward()` (freeing saved activations) and `optimizer.step()` (mutating parameter storage in place and bumping version counters), an undetached `h` still holds a `grad_fn` into chunk 1's dead graph. Calling `loss.backward()` on chunk 2 tries to traverse chunk 1 again and raises `RuntimeError`. Conversely, resetting `h = zeros(...)` on every chunk runs without error but throws away all cross-chunk context.

> [!CHECK Suppose `p1.grad = [3.0, 4.0]` (norm 5.0) and `p2.grad = [12.0]` (norm 12.0), and you call `clip_grad_norm_([p1, p2], max_norm=6.5)`. Predict the returned norm and whether `p1.grad` changes.]
> The global norm is $\sqrt{3^2 + 4^2 + 12^2} = \sqrt{169} = 13.0$ (returned as a float). Because $13.0 > 6.5$, both gradients are scaled by $6.5 / (13.0 + 10^{-6}) \approx 0.5$: `p1.grad` **does** change to `[1.5, 2.0]` and `p2.grad` becomes `[6.0]`, even though `p1.grad`'s individual norm was below `6.5`.

## Specification

Write `clip_grad_norm_`, `RNNLanguageModel`, and `train_truncated_bptt`.

```python
def clip_grad_norm_(parameters, max_norm, eps=1e-6): ...

class RNNLanguageModel(Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, *, generator=None, dtype=dd.float64, device=None): ...
    def forward(self, tokens, h0): ...

def train_truncated_bptt(model, chunks, optimizer, *, max_grad_norm=5.0, dtype=dd.float64, device=None): ...
```

### `clip_grad_norm_(parameters, max_norm, eps=1e-6)`

- Convert `max_norm = float(max_norm)`. Raise `ValueError` if `max_norm < 0.0` or `eps <= 0.0`.
- Materialize `grads = [p.grad for p in parameters if p.grad is not None]` in a single pass so generators work safely.
- If `grads` is empty, return `0.0`.
- Compute the global L2 norm `total_norm = math.sqrt(sum_g sum(g^2))` as a Python `float` **before** clipping.
- Compute `clip_coef = max_norm / (total_norm + eps)`. Only when `clip_coef < 1.0`, scale every gradient tensor in place (`g.data.mul_(clip_coef)`), preserving each `g` tensor and storage object without recording autograd edges.
- Return `total_norm` (the pre-clip global norm) as a Python `float`.

### `RNNLanguageModel(Module)`

- `__init__(self, vocab_size, embed_dim, hidden_dim, *, generator=None, dtype=dd.float64, device=None)`:
  - Calls `super().__init__()`, stores `self.vocab_size` and `self.hidden_dim`, and shares one `rng = generator if generator is not None else random.Random(0)` across four submodules created in this exact order:
    1. `self.embed = Embedding(vocab_size, embed_dim, generator=rng, dtype=dtype, device=device)`
    2. `self.i2h = Linear(embed_dim, hidden_dim, bias=True, generator=rng, dtype=dtype, device=device)`
    3. `self.h2h = Linear(hidden_dim, hidden_dim, bias=False, generator=rng, dtype=dtype, device=device)`
    4. `self.head = Linear(hidden_dim, vocab_size, bias=True, generator=rng, dtype=dtype, device=device)`
- `forward(self, tokens, h0)`:
  - Accepts `tokens` of shape `(B, T)` (int64 `nabla.Tensor` or `dd.Tensor`; unwrap `.data` if needed) and `h0` of shape `(B, H)`.
  - Starting from `h = h0`, for each step $t = 0, \dots, T - 1$: embeds `tokens[:, t]`, updates $h = \tanh(\text{i2h}(x_t) + \text{h2h}(h))$, and appends $\text{head}(h)$ of shape `(B, V)`.
  - Returns `(stack(outputs, dim=1), h)` with shapes `(B, T, V)` and `(B, H)`.

### `train_truncated_bptt(model, chunks, optimizer, *, max_grad_norm=5.0, dtype=dd.float64, device=None)`

- Iterates over `chunks`, where each element is a `(tokens, targets)` pair of shape `(B, T)` (`tokens` may be a `nabla.Tensor` or `dd.Tensor`).
- Initializes `h = None`. For each chunk:
  - On the first chunk (`h is None`), creates `h = zeros((B, model.hidden_dim), dtype=dtype, device=device)`. On every subsequent chunk, detaches the previous chunk's final state with `h = h.detach()`.
  - Calls `optimizer.zero_grad()`, runs `logits, h = model(tokens_dd, h)`, computes `loss = cross_entropy(logits, targets)`, records the pre-update Python float `loss.item()`, and calls `loss.backward()`.
  - If `max_grad_norm is not None`, calls `clip_grad_norm_(model.parameters(), max_grad_norm)`.
  - Calls `optimizer.step()`.
- Returns `(losses, h.detach() if h is not None else None)` (so `chunks = []` returns `([], None)` and a non-empty run returns a detached final hidden state).

## Worked example

Verify your implementation on these exact float64 cases (checked against PyTorch 2.15):

1. **Global clipping:** `p1.grad = [3.0, 4.0]`, `p2.grad = [12.0]`, `max_norm = 6.5`, `eps = 1e-6` gives `total_norm = 13.0`, `clip_coef = 6.5 / (13.0 + 1e-6) ≈ 0.49999996`, and clipped gradients `[1.5, 2.0]` and `[6.0]`.
2. **Truncated BPTT:** `RNNLanguageModel(5, 4, 6, generator=random.Random(19), dtype=dd.float64)` with `Adam(model.parameters(), lr=0.05)`, `max_grad_norm=2.0`, and three chunks `[[0, 1, 2, 3]] -> [[1, 2, 3, 4]]`, `[[4, 0, 1, 2]] -> [[0, 1, 2, 3]]`, `[[3, 4, 0, 1]] -> [[4, 0, 1, 2]]`:

| chunk | pre-update loss | final state `h_last[0]` (after chunk 3) |
|---|---|---|
| 0 | `1.855038` | `[-0.3194, 0.9076, -0.2752, -0.2287, 0.4100, -0.9232]` |
| 1 | `1.681741` | `h_last.requires_grad == False`, `h_last.grad_fn is None` |
| 2 | `1.576516` | matches PyTorch 2.15 step for step to float64 precision |

## Constraints

- `clip_grad_norm_` is compared against `torch.nn.utils.clip_grad_norm_` (L2 norm, `eps=1e-6`) in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), including `max_norm=0.0`, no-clip cases (`total_norm < max_norm`), generators, and empty/`None`-only parameter lists.
- `RNNLanguageModel` and `train_truncated_bptt` are compared step for step against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`), verified to pass a detached hidden state into every chunk after the first, and checked to drive loss down cleanly on a multi-chunk sequence.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every recurrent and state-space language model trainer combines these exact three ingredients: global L2 gradient clipping to prevent exploding updates without rotating the gradient direction, modular layer composition, and truncated backpropagation through time with `detach()` at chunk boundaries so memory stays $O(T)$ over arbitrarily long streams.
