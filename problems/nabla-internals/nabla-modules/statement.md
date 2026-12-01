After this lesson your library organizes learnable weights into composable `Module` trees with automatic parameter discovery, deduplication of tied weights, `zero_grad()`, in-place `.to(target)` casting and device transfer, plus working `Linear` and `Embedding` layers. This is the first lesson of the training stack and gated cells group.

## What is already in your file

Your file already defines:

- `Tensor` with `data`, `requires_grad`, `grad`, `grad_fn`, `is_leaf`, `__hash__` (object-identity hash so tensors can sit in a `set`), `@`, `.mT`, `+`, and integer-tensor indexing `weight[indices]` with accumulating scatter-add gradients.
- `dyad` (`dd`) factories, dtypes (`dd.float64`, `dd.float32`, `dd.int64`), and `dd.Tensor.to(target)` accepting either a `DType` or a `Device`.

Add `import random` at the top of your file if you use `random.Random` for default weight initialization.

Search the file for `# ---- nabla-modules ----`: your four class stubs (`Parameter`, `Module`, `Linear`, and `Embedding`) sit at the end of the file.

## Mental model

In PyTorch, a neural network layer is just a plain Python object whose `__setattr__` watches every attribute assignment and routes `Parameter` instances into `_parameters` and child `Module` instances into `_modules`.

1. **Why `Parameter` is a separate subclass of `Tensor`.** A module often holds both learnable weights and non-learnable state (cached activations, masks, counters). Making `Parameter` a `Tensor` subclass (always a leaf tensor, `requires_grad=True` by default) lets `Module.__setattr__` distinguish learnable parameters from ordinary tensors automatically without a manual registration call for every weight.
2. **Attribute registration and safety guards.** `Module.__init__` initializes `self._parameters = {}` and `self._modules = {}` via `object.__setattr__` (bypassing `Module.__setattr__` to avoid recursion). Afterward, `Module.__setattr__` enforces PyTorch's two safety rules:
   - Assigning a `Parameter` or child `Module` before `super().__init__()` ran raises `AttributeError` rather than silently failing to register the parameter.
   - Overwriting an already-registered parameter or submodule name with a non-`None` value of the wrong kind (for example replacing a `Parameter` with a plain `Tensor` or `int`) raises `TypeError`; assigning `None` sets the slot to `None`, which traversal skips.
3. **Deduplicating tied weights and mutating in place.** Language models routinely tie `emb.weight` and `head.weight` to the exact same `Parameter` object (`self.fc.weight = self.emb.weight`). `named_parameters()` walks `_parameters` before `_modules`, carrying a shared `_seen` set of visited `Parameter` objects so a tied parameter is yielded once under its first dotted name. Likewise, `to(target)` updates `p.data` (and `p.grad` if present) **in place** on each unique `Parameter` object rather than replacing the `Parameter` attribute, so weight tying stays intact after casting or moving devices.

> [!CHECK Suppose `net` defines `self.emb = Embedding(4, 3)` and `self.fc = Linear(3, 4, bias=False)`, then ties `self.fc.weight = self.emb.weight`. Predict `list(net.named_parameters())`, `len(net.parameters())`, and whether `net.fc.weight is net.emb.weight` stays `True` after `net.to(dd.float32)`.]
> `named_parameters()` visits `self.emb` first (recording `emb.weight` in `_seen`), then skips `fc.weight` because it is the same `Parameter` object, yielding only `[("emb.weight", net.emb.weight)]` with `len(net.parameters()) == 1`. Because `to(dd.float32)` updates `p.data` in place on the `Parameter` object, `net.fc.weight is net.emb.weight` remains `True` and both now have dtype `dd.float32`.

## Specification

Write `Parameter`, `Module`, `Linear`, and `Embedding`.

```python
class Parameter(Tensor):
    def __init__(self, data, requires_grad=True): ...

class Module:
    def __init__(self): ...
    def __setattr__(self, name, value): ...
    def __call__(self, *args, **kwargs): ...
    def forward(self, *args, **kwargs): ...
    def named_parameters(self, prefix="", _seen=None): ...
    def parameters(self): ...
    def zero_grad(self): ...
    def to(self, target): ...

class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, *, generator=None, dtype=dd.float64, device=None): ...
    def forward(self, x): ...

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, *, generator=None, dtype=dd.float64, device=None): ...
    def forward(self, indices): ...
```

### `Parameter(Tensor)`

- `__init__(self, data, requires_grad=True)`: accepts either a `dd.Tensor` or a `nabla.Tensor` (unwrapping `data.data` when given a `nabla.Tensor` so a `Parameter` is always a leaf with `grad_fn=None`) and delegates to `super().__init__(raw, requires_grad=requires_grad)`.

### `Module`

- `__init__(self)`: initializes `self._parameters = {}` and `self._modules = {}` using `object.__setattr__`.
- `__setattr__(self, name, value)`:
  - If `value` is a `Parameter`: raises `AttributeError` if `_parameters` is not initialized; stores `params[name] = value` and pops `name` from `_modules` if present.
  - Else if `name` is already in `_parameters`: raises `TypeError` when `value is not None` (including when `value` is a `Module`, matching PyTorch 2.15) or sets `params[name] = None`.
  - Else if `value` is a `Module`: raises `AttributeError` if `_modules` is not initialized; stores `mods[name] = value`.
  - Else if `name` is already in `_modules`: raises `TypeError` when `value is not None` or sets `mods[name] = None`. Plain tensors and ordinary Python attributes on new names are not registered in `_parameters` or `_modules`.
  - Finishes with `super().__setattr__(name, value)`.
- `__call__(self, *args, **kwargs)` calls `self.forward(*args, **kwargs)`; base `forward` raises `NotImplementedError`.
- `named_parameters(self, prefix="", _seen=None)`: generator yielding `(dotted_name, param)` in pre-order (direct `_parameters` first, then child `_modules` recursively with prefix `f"{prefix}{name}."`), skipping `None` entries and already-seen `Parameter` objects via `_seen`.
- `parameters(self)`: returns a `list` of all unique `Parameter`s in `named_parameters()` order.
- `zero_grad(self)`: sets `p.grad = None` for every `p` in `self.parameters()`.
- `to(self, target)`: for every `p` in `self.parameters()`, replaces `p.data = p.data.to(target)` and, if `p.grad is not None`, replaces `p.grad = Tensor(p.grad.data.to(target), requires_grad=False)`. Returns `self`.

### `Linear(Module)`

- `__init__(self, in_features, out_features, bias=True, *, generator=None, dtype=dd.float64, device=None)`: calls `super().__init__()`, stores `self.in_features` and `self.out_features`, uses `generator` (a `random.Random`) or `random.Random(0)` if `None`, and initializes `self.weight` with shape `(out_features, in_features)` from `rng.uniform(-bound, bound)` where `bound = 1.0 / math.sqrt(in_features)` (matching `nn.Linear`). When `bias` is true, initializes `self.bias` with shape `(out_features,)` from the same uniform range; otherwise sets `self.bias = None`.
- `forward(self, x)`: computes `x @ self.weight.mT` and adds `self.bias` when `self.bias is not None` (supports 1D, 2D, and batched 3D+ inputs).

### `Embedding(Module)`

- `__init__(self, num_embeddings, embedding_dim, *, generator=None, dtype=dd.float64, device=None)`: calls `super().__init__()`, stores `self.num_embeddings` and `self.embedding_dim`, uses `generator` or `random.Random(0)` if `None`, and initializes `self.weight` with shape `(num_embeddings, embedding_dim)` from `rng.gauss(0.0, 1.0)` (matching `nn.Embedding`).
- `forward(self, indices)`: returns `self.weight[indices]`.

## Verification table

Confirm your implementation matches these float64 outcomes (verified against PyTorch 2.15):

| scenario | expected result |
|---|---|
| `Linear(3, 2)` with `weight = [[1, -2, 0.5], [0, 3, -1]]`, `bias = [0.5, -0.5]`, `x = [[2, 1, -2]]`; `y = lin(x); y.sum().backward()` | `y == [[-0.5, 4.5]]`, `x.grad == [[1.0, 1.0, -0.5]]`, `w.grad == [[2.0, 1.0, -2.0], [2.0, 1.0, -2.0]]`, `b.grad == [1.0, 1.0]` |
| `Embedding(3, 2)` with `weight = [[1, 2], [3, 4], [5, 6]]`, `idx = [1, 0, 1]`; `out = emb(idx); out.sum().backward()` | `out == [[3, 4], [1, 2], [3, 4]]`, `w.grad == [[1, 1], [2, 2], [0, 0]]` |
| `TinyNet` with `emb = Embedding(4, 3)`, `fc = Linear(3, 4, bias=False)`, `fc.weight = emb.weight` | `list(dict(net.named_parameters())) == ["emb.weight"]`, `len(net.parameters()) == 1` |
| Assigning `Parameter` or `Module` before `super().__init__()` | raises `AttributeError` |
| Replacing a registered `Parameter` with a plain `Tensor` vs `None` | plain `Tensor` raises `TypeError`; `None` succeeds and is omitted from `named_parameters()` |

## Constraints

- Forward outputs and gradients of `Linear`, `Embedding`, and nested `Module` trees are compared against PyTorch 2.15 (`nn.Linear`, `nn.Embedding`) in float64 (`rtol=1e-9, atol=1e-9`).
- `Linear` and `Embedding` must respect `generator`, `dtype`, and `device`, and `Module.to(target)` must work for both `DType` casts (such as `dd.float32`) and `Device` transfers (including opaque devices).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every PyTorch neural network, from a two-layer MLP to a multi-billion-parameter transformer, relies on `Module.__setattr__`, `Parameter` registration, deduplicated `named_parameters()` for weight tying, and recursive `zero_grad()` / `to()` traversal so optimizers, checkpointing, and mixed-precision casting work uniformly across arbitrary module hierarchies.
