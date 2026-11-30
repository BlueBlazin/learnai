After this lesson your library trains a recurrent language model end to end with bias-corrected Adam, drives cross-entropy loss near zero on a shifted token sequence, and replays the exact sequence autoregressively from its first token. This is the milestone of `backprop-by-hand` (the training milestone group): every layer, backward pass, unrolled BPTT loop, and norm clipper you derived by hand works together to produce a real trained model with no autodiff library anywhere in the file.

## What is already in your file

From the earlier lessons, your file has `rnn_loss_and_grads` (`bptt`), `clip_grad_norm` (`gradient-norms-and-clipping`), `rnn_step_forward` (`rnn-step-backward`), and `affine_forward` (`affine-tanh-backward`).

This lesson also includes `init_rnn_params(vocab_size, embed_dim, hidden_dim, rng)` **given** complete under `# ---- rnn-memorize (given) ----`. It draws float64 parameters `"E"` `(vocab_size, embed_dim)`, `"W"` `(embed_dim, hidden_dim)`, `"U"` `(hidden_dim, hidden_dim)`, `"b"` `(hidden_dim,)`, `"V"` `(hidden_dim, vocab_size)`, and `"c"` `(vocab_size,)` from a `numpy.random.Generator`.

Search the file for the comment line `# ---- rnn-memorize ----`: all four stubs (`Adam.__init__`, `Adam.step`, `train_rnn`, and `greedy_generate`) sit under it in one place.

## Mental model

**Bias-corrected Adam.** Plain gradient descent uses one global learning rate for every parameter, even when different weights have very different gradient scales across time steps. Adam maintains two exponential moving averages per parameter array, both initialized to zeros: the first moment $m$ (smoothed gradient) and the second moment $v$ (smoothed squared gradient). On step $t = 1, 2, \dots$ with decay rates $\beta_1, \beta_2 \in [0, 1)$, learning rate $\alpha \ge 0$, stability constant $\varepsilon > 0$, and gradient $g$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g, \qquad
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g^2 .
$$

Because $m_0 = 0$ and $v_0 = 0$, the raw averages are pulled toward zero on early steps. Dividing by $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$ removes that initialization bias:

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad
\theta \leftarrow \theta - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} .
$$

Notice that $\varepsilon$ sits outside the square root, matching `torch.optim.Adam`.

> [!CHECK On step $t = 1$ with $\beta_1 = 0.9$, $\beta_2 = 0.999$, and a constant gradient $g_1 = 1.0$, compare $m_1 / \sqrt{v_1}$ (without bias correction) against $\hat{m}_1 / \sqrt{\hat{v}_1}$ (with bias correction).]
> Without bias correction, $m_1 = 0.1$ and $v_1 = 0.001$, so $m_1 / \sqrt{v_1} \approx 3.162$: the step is over 3x too large because $v_1$ shrinks by $1000\times$ while $m_1$ shrinks by only $10\times$. With bias correction, $\hat{m}_1 = 0.1 / 0.1 = 1.0$ and $\hat{v}_1 = 0.001 / 0.001 = 1.0$, so $\hat{m}_1 / \sqrt{\hat{v}_1} = 1.0$.

**Memorizing a shifted sequence and replaying it.** To train an RNN language model on a token sequence `seq` of length $L$, form the shifted pair `tokens = [seq[:-1]]` and `targets = [seq[1:]]` of shape `(1, L - 1)`. When `seq` repeats tokens with different successors (for example `1` followed by `2`, then `4`, then `6`), a memoryless bigram table cannot drive the loss to zero; the RNN must store context in its hidden state $h_t$. After training, autoregressive greedy decoding starts from `tok = start_token` and hidden state $h_0$, runs `rnn_step_forward` and `affine_forward`, picks `tok = argmax(logits[0])`, and feeds both the new `tok` and updated hidden state $h$ into the next step.

## Specification

Write the bodies of the four stubs in the starter. Signatures are fixed.

```python
class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8): ...
    def step(self, grads): ...

def train_rnn(
    params,
    tokens,
    targets,
    *,
    steps,
    lr=1e-2,
    max_grad_norm=5.0,
    betas=(0.9, 0.999),
    eps=1e-8,
): ...

def greedy_generate(params, start_token, length, h0=None): ...
```

### `Adam`

- `params` is a dict mapping parameter names to float64 arrays. Store a reference to `params` so `step` updates each array in place.
- Validate hyperparameters in `__init__`: convert `lr`, `betas[0]`, `betas[1]`, and `eps` to float; require `lr >= 0`, `0 <= betas[0] < 1`, `0 <= betas[1] < 1`, and `eps > 0`. Raise `ValueError` otherwise.
- Initialize per-parameter float64 zero arrays for the first and second moments, and a step counter starting at `0`.
- `step(grads)`: increment the step counter by `1` before computing bias corrections. For every `name, param` in `params`, convert `grads[name]` to float64 and raise `ValueError` if its shape does not match `param.shape`. Update the moments, compute $\hat{m}_t$ and $\hat{v}_t$, and apply `param -= lr * m_hat / (np.sqrt(v_hat) + eps)` in place.

### `train_rnn(params, tokens, targets, *, steps, lr=1e-2, max_grad_norm=5.0, betas=(0.9, 0.999), eps=1e-8)`

- Raise `ValueError` if `steps < 0` or if `tokens` is not a non-empty 2-D array of shape `(B, T)` with `B >= 1` and `T >= 1` (and propagate `ValueError` from `Adam`, `rnn_loss_and_grads`, or `clip_grad_norm`).
- Copy every array in `params` into a new dict of float64 arrays (`copy=True`) so the caller's dict and arrays are never mutated.
- Construct `Adam(trained, lr=lr, betas=betas, eps=eps)`.
- Run `steps` iterations. In each iteration:
  1. Create a fresh zero initial hidden state `h0 = np.zeros((B, H), dtype=np.float64)` where `H = trained["U"].shape[0]`.
  2. Call `loss, grads, _ = rnn_loss_and_grads(tokens, targets, h0, trained)`.
  3. Append the pre-update `loss` (Python `float`) to `losses`.
  4. If `max_grad_norm is not None`, clip `grads` with `grads, _ = clip_grad_norm(grads, max_grad_norm)`.
  5. Call `optimizer.step(grads)`.
- Return `(trained, losses)` where `losses` is a list of `steps` Python floats. When `steps == 0`, return `(trained, [])` without running any forward or backward pass.

### `greedy_generate(params, start_token, length, h0=None)`

- Raise `ValueError` if `length < 1`.
- Convert the six arrays `"E"`, `"W"`, `"U"`, `"b"`, `"V"`, `"c"` in `params` to float64, with `vocab = E.shape[0]` and `H = U.shape[0]`.
- Convert `tok = int(start_token)` and raise `ValueError` if `tok < 0` or `tok >= vocab`.
- If `h0 is None`, set `h = np.zeros((1, H), dtype=np.float64)`; otherwise convert `h0` to float64 and raise `ValueError` if `h.shape != (1, H)`.
- Return a `list[int]` of length `length` starting with `[tok]`. For each of the remaining `length - 1` steps: run `h, _ = rnn_step_forward(np.array([tok], dtype=np.int64), h, E, W, U, b)`, compute `logits, _ = affine_forward(h, V, c)`, select `tok = int(np.argmax(logits[0]))`, and append `tok`.

## Example

1. **Two steps of `Adam`.** Start with `params = {"w": np.array([1.0, -2.0])}`, `lr = 0.1`, `betas = (0.9, 0.999)`, `eps = 1e-8`:
   - Step 1 with `g = [0.5, -1.0]`: $m_1 = [0.05, -0.1]$, $v_1 = [0.00025, 0.001]$, $\hat{m}_1 = [0.5, -1.0]$, $\hat{v}_1 = [0.25, 1.0]$, updated `w = [0.9, -1.9]`.
   - Step 2 with `g = [0.25, -0.5]`: $m_2 = [0.07, -0.14]$, $v_2 = [0.00031225, 0.001249]$, $\hat{m}_2 = [0.368421, -0.736842]$, $\hat{v}_2 = [0.156203, 0.624812]$, updated `w = [0.806782, -1.806782]`.
2. **Memorize and replay.** With `seq = [0, 1, 2, 3, 1, 2, 0, 3, 2, 1]`, `tokens = np.array([seq[:-1]])`, `targets = np.array([seq[1:]])`, and `params = init_rnn_params(4, 8, 16, np.random.default_rng(0))`, running `train_rnn(params, tokens, targets, steps=200, lr=0.05, max_grad_norm=5.0)` gives `losses[0] = 1.354208`, `losses[1] = 0.908643`, and `losses[-1] = 0.000109`. Calling `greedy_generate(trained, start_token=0, length=10)` reproduces `[0, 1, 2, 3, 1, 2, 0, 3, 2, 1]`.

## Constraints

- All floating-point computations run in `numpy.float64`; token arrays are integer indices cast to `int64`.
- `Adam` is checked against `torch.optim.Adam` in float64 (`rtol = 1e-12`, `atol = 1e-12`).
- `train_rnn` is checked step for step against `torch.autograd` + `torch.nn.utils.clip_grad_norm_` + `torch.optim.Adam` in float64 (`rtol = 1e-10`, `atol = 1e-10`).
- Memorization tests train on a length-16 sequence with repeated tokens, requiring final loss `< 0.05` and exact greedy regeneration of the full sequence.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Overfitting a single short sequence to near-zero loss is the fastest end-to-end diagnostic for any language-model training loop: if a sign, transpose, scatter-add, bias correction, or feedback step is wrong, loss stalls or generation diverges. Passing this milestone proves that every gradient you derived across the module optimizes a real recurrent model on its own.
