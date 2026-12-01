## The idea

Optimizers sit directly on top of `Module.parameters()` and `no_grad()`, turning accumulated leaf gradients into in-place parameter updates:

1. **Materialize once (`list(params)`).** `Module.parameters()` returns a list, but callers frequently pass generator expressions (such as filtering frozen parameters). Storing `list(params)` guarantees `zero_grad()` and every `step()` see the full parameter set.
2. **In-place storage updates under `no_grad()`.** Mutating `p.data` in place (`p.data.sub_(...)`) inside `with no_grad():` preserves the `Parameter` object and its underlying `Storage`, keeps tied weights synchronized, avoids building a cross-iteration autograd graph, and bumps `p.data._storage._version` so any lingering unreleased backward graph detects the mutation.
3. **Exact PyTorch semantics for `SGD` and `Adam`.**
   - Parameters with `p.grad is None` are skipped completely (no state allocation, no momentum decay, no Adam step increment). Parameters with an explicit zero gradient still step.
   - Coupled L2 weight decay forms `d_p = p.grad.data + p.data * weight_decay` into a new tensor without mutating `p.grad.data`.
   - `SGD` initializes its momentum buffer to `d_p.clone()` on the first step and updates `buf = momentum * buf + d_p` thereafter (undampened PyTorch momentum).
   - `Adam` tracks a per-parameter step count $t$, updates $m_t$ and $v_t$ in place, applies bias correction $\text{bc}_1 = 1 - \beta_1^t$ and $\text{bc}_2 = 1 - \beta_2^t$, and adds $\varepsilon$ outside the square root.

## Reference solution (Python)

```python
class Optimizer:
    def __init__(self, params):
        self.params = list(params)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params, lr=1e-2, momentum=0.0, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.buffers = {}

    def step(self):
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if self.weight_decay != 0.0:
                    d_p = d_p + p.data * self.weight_decay
                if self.momentum != 0.0:
                    buf = self.buffers.get(p)
                    if buf is None:
                        buf = d_p.clone()
                        self.buffers[p] = buf
                    else:
                        buf.mul_(self.momentum).add_(d_p)
                    d_p = buf
                p.data.sub_(d_p * self.lr)


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        beta1, beta2 = float(betas[0]), float(betas[1])
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params)
        self.lr = float(lr)
        self.betas = (beta1, beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.state = {}

    def step(self):
        beta1, beta2 = self.betas
        with no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad.data
                if self.weight_decay != 0.0:
                    g = g + p.data * self.weight_decay
                st = self.state.get(p)
                if st is None:
                    st = {
                        "step": 0,
                        "m": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                        "v": dd.zeros(p.shape, dtype=p.dtype, device=p.device),
                    }
                    self.state[p] = st
                st["step"] += 1
                t = st["step"]
                st["m"].mul_(beta1).add_(g * (1.0 - beta1))
                st["v"].mul_(beta2).add_((g * g) * (1.0 - beta2))
                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                step_size = self.lr / bc1
                denom = (st["v"] / bc2).sqrt() + self.eps
                p.data.sub_((st["m"] / denom) * step_size)
```

## Common mistakes

- **Not materializing `params` into a list** (`optimizer_exhausts_generator`): passing a generator exhausts it during `zero_grad()`, so `step()` loops over an empty iterator and never updates weights.
- **Rebinding `p.data` instead of mutating in place** (`sgd_rebinds_data`): breaks shared storage references (such as views or tied weights) and leaves the original storage version counter unchanged.
- **Using EMA momentum `mu * buf + (1 - mu) * d_p` instead of PyTorch's undampened momentum** (`sgd_ema_momentum`): shrinks every gradient contribution by $(1 - \mu)$.
- **Forgetting `weight_decay` in `SGD.step()`** (`sgd_no_weight_decay`): ignores the L2 regularization penalty.
- **Mutating `p.grad.data` in place when adding weight decay** (`sgd_mutates_grad`): corrupts the stored gradient observed by callers or logging hooks after `step()`.
- **Omitting Adam bias correction** (`adam_no_bias_correction`): severely shrinks early steps when $\beta_1 = 0.9, \beta_2 = 0.999$.
- **Placing `eps` inside the square root** (`adam_eps_inside_sqrt`): computes $\sqrt{\hat{v}_t + \varepsilon}$ instead of $\sqrt{\hat{v}_t} + \varepsilon$, distorting updates when $\hat{v}_t$ is small or $\varepsilon$ is moderate.
- **Sharing one global step counter across all parameters in `Adam`** (`adam_shared_step_counter`): produces wrong bias correction for parameters whose gradients were `None` on earlier steps.
- **Applying decoupled AdamW weight decay inside `Adam`** (`adam_decoupled_wd`): shrinks `p` directly by $1 - \eta \lambda$ instead of adding $\lambda p$ to the gradient $g$ as PyTorch's default `Adam` does.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

Each `step()` visits every parameter with a non-`None` gradient once, performing $O(N)$ elementwise arithmetic for $N$ total scalar weights. Memory overhead is $0$ for plain SGD, $O(N)$ for SGD with momentum (one velocity tensor per parameter), and $O(2N)$ for Adam (first and second moment tensors per parameter).

## In the wild

In PyTorch 2.15:

- **`torch/optim/optimizer.py`** (`Optimizer.__init__`, `Optimizer.zero_grad`): organizes parameters into `param_groups` (allowing per-layer learning rates and weight decay), defaults `zero_grad(set_to_none=True)` to setting `.grad = None` (matching `nabla`'s `Optimizer.zero_grad`), and wraps `step` in `_use_grad_for_differentiable` (which enters `torch.no_grad()` unless `differentiable=True`).
- **`torch/optim/sgd.py`** (`SGD.step`, `_single_tensor_sgd`, `_multi_tensor_sgd`): applies coupled L2 weight decay via out-of-place `grad = grad.add(param, alpha=weight_decay)`, initializes `momentum_buffer` with `grad.detach().clone()` on the first step, and dispatches to fused or foreach multi-tensor kernels (`torch._foreach_add_`, `torch._foreach_mul_`) to amortize Python launch overhead across hundreds of parameter tensors.
- **`torch/optim/adam.py`** (`Adam._init_group`, `_single_tensor_adam`): lazily allocates per-parameter `state[p]` with `step`, `exp_avg`, and `exp_avg_sq` only when `p.grad is not None`, supports `decoupled_weight_decay=True` (equivalent to `AdamW`), and writes `denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)` followed by `param.addcdiv_(exp_avg, denom, value=-step_size)`. Note that PyTorch's `Adam` accepts `eps=0.0` (`0.0 <= eps`), whereas `nabla.Adam` requires `eps > 0.0` to prevent division by zero on zero gradients.
