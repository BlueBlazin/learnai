After this lesson your library can train any `Module` with standard stateful optimizers: `Optimizer`, `SGD` (with PyTorch-style momentum and L2 weight decay), and `Adam` (with per-parameter bias-corrected moment estimates and L2 weight decay). This is the second lesson of the training stack and gated cells group.

## What is already in your file

Your file already defines:

- `Tensor` and `Parameter`, with `data`, `grad`, `shape`, `dtype`, `device`, `requires_grad`, `is_leaf`, and object-identity `__hash__` so parameters can serve as dictionary keys.
- `no_grad()` context manager and in-place `dyad` (`dd`) tensor operations (`add_`, `sub_`, `mul_`, `clone`, `sqrt`, `dd.zeros`).
- `Module`, `Linear`, and `Embedding` from the previous lesson.

Search the file for `# ---- nabla-optimizers ----`: your three class stubs (`Optimizer`, `SGD`, and `Adam`) sit at the end of the file.

## Mental model

An optimizer decouples parameter update rules from model code. It holds a materialized list of tracked parameters and per-parameter state (velocity buffers for `SGD`, step counters and exponential moving averages for `Adam`), and updates every parameter's underlying storage **in place** without extending the autograd graph.

1. **Why `Optimizer` materializes `list(params)`.** Callers routinely pass a generator such as `(p for p in model.parameters() if p.requires_grad)`. Storing the iterable directly would exhaust it on the first `zero_grad()` call, leaving `step()` with nothing to update.
2. **In-place updates under `no_grad()`.** Every parameter update runs inside `with no_grad():` and mutates `p.data` in place (for example via `p.data.sub_(...)`). Updating `p.data` in place preserves the `Parameter` object identity, keeps shared/tied weight references pointing to the same storage, increments the storage version counter (so stale saved tensors from an unreleased graph are caught), and never records backward edges.
3. **Skipping `None` gradients and not mutating `.grad`.** If a parameter was unused on the current backward pass, `p.grad` is `None`: both `SGD` and `Adam` skip it completely without updating its momentum buffer or incrementing its Adam step counter. By contrast, a parameter whose `.grad` is an explicit zero tensor *does* step (its momentum and moments decay, and weight decay still pulls it toward zero). When applying L2 weight decay (`d_p = g + weight_decay * p`), compute a fresh tensor rather than mutating `p.grad.data` in place so callers inspecting `p.grad` after `step()` still see the true gradient.
4. **PyTorch's SGD momentum convention.** Unlike exponential moving average (EMA) updates, PyTorch's `SGD` with dampening `0` initializes each parameter's velocity buffer on its first step to the (weight-decayed) gradient itself, $b_1 = g_1$, and on every subsequent step updates $b_t = \mu b_{t-1} + g_t$ and $\theta_t = \theta_{t-1} - \eta b_t$.
5. **Adam's per-parameter bias correction.** Adam maintains a first moment $m_t$ and raw second moment $v_t$ initialized to zero, together with a **per-parameter** step counter $t$. Because $m_0 = v_0 = 0$, the raw averages are biased toward zero early in training. Dividing by $1 - \beta_1^t$ and $1 - \beta_2^t$ removes that bias, and adding $\varepsilon$ **outside** the square root ($\sqrt{\hat{v}_t} + \varepsilon$) stabilizes small denominators.

> [!CHECK Suppose an `Adam` optimizer tracks two parameters `p1` and `p2` with `betas=(0.9, 0.999)` and `eps=1e-8`. On step 1, `p1` receives a gradient while `p2.grad` is `None`. On step 2, both receive non-zero constant gradients. Predict `p2`'s bias-correction step count `t` on step 2, and whether a shared global step counter gives the same update for `p2`.]
> On step 2, `p2` is stepping for the first time, so its per-parameter step count is `t = 1` (giving $\hat{m}_1 = g$ and $\hat{v}_1 = g^2$, an update magnitude of approximately `lr`). A shared global step counter would use `t = 2` for `p2`, dividing $(1 - \beta_1) g$ by $1 - \beta_1^2 = (1 - \beta_1)(1 + \beta_1)$ and shrinking `p2`'s step by a factor of $1 / (1 + \beta_1)$ (and distorting $\hat{v}$ by $\sqrt{1 + \beta_2}$).

## Specification

Write `Optimizer`, `SGD`, and `Adam`.

```python
class Optimizer:
    def __init__(self, params): ...
    def zero_grad(self): ...
    def step(self): ...

class SGD(Optimizer):
    def __init__(self, params, lr=1e-2, momentum=0.0, weight_decay=0.0): ...
    def step(self): ...

class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0): ...
    def step(self): ...
```

### `Optimizer`

- `__init__(self, params)`: materializes `self.params = list(params)` so iterators and generators can be iterated repeatedly.
- `zero_grad(self)`: sets `p.grad = None` for every `p` in `self.params`.
- `step(self)`: abstract base method that raises `NotImplementedError`.

### `SGD(Optimizer)`

- `__init__(self, params, lr=1e-2, momentum=0.0, weight_decay=0.0)`:
  - Validates `lr >= 0.0`, `momentum >= 0.0`, and `weight_decay >= 0.0`, raising `ValueError` if any check fails.
  - Calls `super().__init__(params)`, stores `self.lr`, `self.momentum`, and `self.weight_decay` as Python `float`s, and initializes per-parameter momentum storage.
- `step(self)`: runs under `no_grad()`. For each `p` in `self.params`:
  - If `p.grad is None`, skip `p`.
  - Start with `d_p = p.grad.data`.
  - If `weight_decay != 0.0`, replace `d_p` with `d_p + p.data * weight_decay` without mutating `p.grad.data`.
  - If `momentum != 0.0`: on `p`'s first step, create a cloned momentum buffer initialized to `d_p`; on later steps, update the buffer in place to `momentum * buf + d_p`; then use the buffer as `d_p`.
  - Update `p.data` in place by subtracting `d_p * lr` (preserving `p` and `p.data`'s storage object and incrementing its version counter).

### `Adam(Optimizer)`

- `__init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`:
  - Validates `lr >= 0.0`, `0.0 <= beta1 < 1.0`, `0.0 <= beta2 < 1.0`, `eps > 0.0`, and `weight_decay >= 0.0`, raising `ValueError` if any check fails.
  - Calls `super().__init__(params)`, stores `self.lr`, `self.betas` (tuple of two `float`s), `self.eps`, and `self.weight_decay`, and initializes per-parameter state storage.
- `step(self)`: runs under `no_grad()`. For each `p` in `self.params`:
  - If `p.grad is None`, skip `p` (do not initialize state or increment its step counter).
  - Start with `g = p.grad.data`. If `weight_decay != 0.0`, set `g = g + p.data * weight_decay` without mutating `p.grad.data` (coupled L2 weight decay, matching PyTorch `torch.optim.Adam` with its default `decoupled_weight_decay=False`).
  - Lazily initialize per-parameter state `step = 0` and zero tensors `m`, `v` matching `p.shape`, `p.dtype`, and `p.device`.
  - Increment `t = step + 1`, then update moments in place:
    $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g^2$$
  - Compute bias-corrected step using $\text{bc}_1 = 1 - \beta_1^t$ and $\text{bc}_2 = 1 - \beta_2^t$:
    $$\theta_t = \theta_{t-1} - \frac{\eta}{\text{bc}_1} \cdot \frac{m_t}{\sqrt{v_t / \text{bc}_2} + \varepsilon}$$
  - Apply the subtraction to `p.data` in place (preserving storage identity and bumping its version counter).

## Worked example

Consider `p = Parameter(dd.tensor([2.0, -1.0], dtype=dd.float64))` minimizing $L(p) = \sum p_i^2$ (so $\nabla_p L = 2p$) with `SGD([p], lr=0.1, momentum=0.9, weight_decay=0.1)`:

1. **Step 1:** $g_1 = [4.0, -2.0]$. Adding L2 weight decay gives $d_1 = g_1 + 0.1 \cdot [2.0, -1.0] = [4.2, -2.1]$. Because this is `p`'s first step, the momentum buffer starts at $b_1 = [4.2, -2.1]$, giving $p_1 = [2.0, -1.0] - 0.1 \cdot [4.2, -2.1] = [1.58, -0.79]$.
2. **Step 2:** $g_2 = [3.16, -1.58]$ and $d_2 = [3.16, -1.58] + 0.1 \cdot [1.58, -0.79] = [3.318, -1.659]$. Updating the buffer gives $b_2 = 0.9 \cdot [4.2, -2.1] + [3.318, -1.659] = [7.098, -3.549]$, so $p_2 = [1.58, -0.79] - 0.1 \cdot [7.098, -3.549] = [0.8702, -0.4351]$.

For `Adam`, verify these float64 outcomes (all checked against PyTorch 2.15):

| scenario | expected `p` after step 1 | expected `p` after step 2 |
|---|---|---|
| `SGD([2.0, -1.0], lr=0.1, momentum=0.9, weight_decay=0.1)` on $\sum p_i^2$ | `[1.58, -0.79]` | `[0.8702, -0.4351]` |
| `Adam([1.0, -2.0], lr=0.1, betas=(0.9, 0.999), eps=1e-8)` with constant `grad = [0.5, -2.0]` | `[0.9, -1.9]` | `[0.8, -1.8]` |
| `Adam([2.0, -1.0], lr=0.1, betas=(0.5, 0.75), eps=1e-4, weight_decay=0.1)` on $\sum p_i^2$ | `[1.900002, -0.900005]` | `[1.800527, -0.801156]` |

## Constraints

- Multi-step trajectories of `SGD` and `Adam` (across `float64` and `float32`, with momentum, weight decay, skipped `None` gradients, and explicit zero gradients) are compared against PyTorch 2.15 (`torch.optim.SGD` and `torch.optim.Adam`) within `rtol=1e-10, atol=1e-10` in float64 and `rtol=1e-5, atol=1e-5` in float32.
- Updates must mutate each parameter's `.data` storage in place without mutating `p.grad.data` or creating autograd graph nodes, and must work on opaque `dyad` devices.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every modern deep learning training loop relies on stateful, in-place optimizers that keep parameter identity and version counters intact while tracking per-parameter statistics lazily across sparse or conditional backward passes.
