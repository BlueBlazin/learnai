## The idea

Closing the training loop requires three small pieces on top of the manual BPTT engine:

1. **Bias-corrected Adam (`Adam`).** Tracking per-parameter first and second moments ($m$ and $v$) adapts the effective step size of each coordinate to its recent gradient scale, which helps recurrent models where embedding, recurrent, and output weights have very different gradient magnitudes. Because both moments start at zero, dividing by $1 - \beta_1^t$ and $1 - \beta_2^t$ removes the startup shrinkage on early iterations. Putting $\varepsilon$ outside $\sqrt{\hat{v}_t}$ matches `torch.optim.Adam`.
2. **A clean training loop (`train_rnn`).** Copying `params` up front keeps the function free of hidden side effects on the caller's arrays. Each step starts from a zero hidden state `h0`, evaluates the pre-update loss and gradients with `rnn_loss_and_grads`, optionally scales all gradients together with `clip_grad_norm`, and applies one in-place `Adam.step`.
3. **Autoregressive greedy decoding (`greedy_generate`).** Starting from `start_token` and `h0`, each step advances the recurrent state with `rnn_step_forward`, projects to vocabulary logits with `affine_forward`, takes `argmax`, and feeds the chosen token and updated hidden state back into the next step. On a sequence with repeated tokens, exact regeneration proves that the trained hidden state disambiguates context rather than memorizing bigrams.

## Reference solution (Python)

```python
class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        beta1, beta2 = float(betas[0]), float(betas[1])
        if lr < 0.0:
            raise ValueError(f"lr must be non-negative, got {lr}")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.params = params
        self.lr = float(lr)
        self.betas = (beta1, beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}

    def step(self, grads):
        self.t += 1
        beta1, beta2 = self.betas
        bc1 = 1.0 - beta1**self.t
        bc2 = 1.0 - beta2**self.t
        for name, param in self.params.items():
            g = np.asarray(grads[name], dtype=np.float64)
            if g.shape != param.shape:
                raise ValueError(
                    f"grad shape mismatch for {name!r}: expected {param.shape}, got {g.shape}"
                )
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * g
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (g * g)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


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
):
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    trained = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
    t_arr = np.asarray(tokens)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] == 0:
        raise ValueError(f"tokens must be non-empty 2-D (B, T), got {t_arr.shape}")
    B = t_arr.shape[0]
    H = trained["U"].shape[0]
    optimizer = Adam(trained, lr=lr, betas=betas, eps=eps)
    losses = []
    for _ in range(steps):
        h0 = np.zeros((B, H), dtype=np.float64)
        loss, grads, _ = rnn_loss_and_grads(tokens, targets, h0, trained)
        losses.append(loss)
        if max_grad_norm is not None:
            grads, _ = clip_grad_norm(grads, max_grad_norm)
        optimizer.step(grads)
    return trained, losses


def greedy_generate(params, start_token, length, h0=None):
    if length < 1:
        raise ValueError(f"length must be at least 1, got {length}")
    E = np.asarray(params["E"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    U = np.asarray(params["U"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    V = np.asarray(params["V"], dtype=np.float64)
    c = np.asarray(params["c"], dtype=np.float64)

    vocab = E.shape[0]
    H = U.shape[0]
    tok = int(start_token)
    if tok < 0 or tok >= vocab:
        raise ValueError(f"start_token {tok} out of range [0, {vocab})")

    if h0 is None:
        h = np.zeros((1, H), dtype=np.float64)
    else:
        h = np.asarray(h0, dtype=np.float64)
        if h.shape != (1, H):
            raise ValueError(f"expected h0 shape (1, {H}), got {h.shape}")

    generated = [tok]
    for _ in range(length - 1):
        h, _ = rnn_step_forward(np.array([tok], dtype=np.int64), h, E, W, U, b)
        logits, _ = affine_forward(h, V, c)
        tok = int(np.argmax(logits[0]))
        generated.append(tok)
    return generated
```

## Common mistakes

- **Omitting bias correction** (`missing_bias_correction`): using raw `m` and `v` without dividing by `1 - beta1**t` and `1 - beta2**t` overshoots on early steps by roughly `sqrt(1 - beta2) / (1 - beta1)` (over `3x` on step 1 with default betas).
- **Putting `eps` inside the square root** (`eps_inside_sqrt`): computing `sqrt(v_hat + eps)` instead of `sqrt(v_hat) + eps` changes the denominator whenever `v_hat` is small or `eps` is non-tiny, breaking agreement with `torch.optim.Adam`.
- **Using a stale step counter** (`stale_step_counter`): failing to increment `t` before computing `1 - beta**t` either divides by zero on step 1 or freezes bias correction at step 1 for all later steps.
- **Mutating the caller's `params` in `train_rnn`** (`mutates_caller_params`): passing `params` directly to `Adam` (or doing a shallow `dict(params)` copy without copying the arrays) overwrites the caller's initial weights.
- **Ignoring `max_grad_norm`** (`skips_grad_clipping`): skipping `clip_grad_norm` changes every step whose global norm exceeds `max_grad_norm` and leaves recurrent training vulnerable to exploding spikes.
- **Recording post-update loss** (`records_post_update_loss`): evaluating `losses` after `optimizer.step(grads)` shifts the loss curve by one step and pays an extra forward pass per iteration.
- **Not feeding back the predicted token in `greedy_generate`** (`repeats_start_token`): passing `start_token` at every step instead of the latest argmax token keeps the decoder stuck on the initial input.
- **Not updating the hidden state in `greedy_generate`** (`freezes_hidden_state`): discarding the new `h` from `rnn_step_forward` turns generation into a memoryless bigram model that fails as soon as a token repeats with different successors.
- **Importing an autograd library** (`uses_autograd`): violates the module's no-autograd rule.

## Complexity

Let $P$ be the total number of scalar parameters across `"E"`, `"W"`, `"U"`, `"b"`, `"V"`, and `"c"`. `Adam` holds $2P$ floats of optimizer state (`m` and `v`) and takes $O(P)$ time per step. `train_rnn` runs `steps` full forward-backward passes, taking $O(\text{steps} \cdot (T B (D H + H^2 + H V) + P))$ time and $O(T B (D + H + V) + P)$ memory. `greedy_generate` takes $O(\text{length} \cdot (D H + H^2 + H V))$ time and $O(H + V)$ working memory.

## In the wild

Adam was introduced in Kingma and Ba, "Adam: A Method for Stochastic Optimization" (ICLR 2015, arXiv:1412.6980). In PyTorch 2.15, `torch.optim.Adam` lives in `torch/optim/adam.py`, with its per-tensor update in `_single_tensor_adam`.

- **The same.** `_single_tensor_adam` increments each parameter's step counter `step_t += 1`, updates `exp_avg` via `lerp_(grad, 1 - beta1)` and `exp_avg_sq` via `mul_(beta2).addcmul_(grad, grad, value=1 - beta2)`, computes `bias_correction1 = 1 - beta1**step` and `bias_correction2 = 1 - beta2**step`, forms `denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)` (with `eps` outside the square root), and applies `param.addcdiv_(exp_avg, denom, value=-lr / bias_correction1)`. Algebraically this is identical to `param -= lr * m_hat / (sqrt(v_hat) + eps)`.
- **Different.** PyTorch folds `1 / bias_correction1` into `step_size` and divides `sqrt(exp_avg_sq)` by `sqrt(bias_correction2)` rather than allocating temporary `m_hat` and `v_hat` arrays; on GPUs it batches all parameters into fused multi-tensor kernels (`_multi_tensor_adam` / `_fused_adam`) to cut kernel launch overhead; and it supports decoupled weight decay (`AdamW`), `amsgrad`, `capturable` CUDA-graph steps, and `differentiable` optimization.
