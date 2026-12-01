## The idea

`Parameter` and `Module` form the parameter-management tree that sits between raw autograd tensors and optimizers:

1. **`Parameter(Tensor)`** marks a leaf `Tensor` as learnable (`requires_grad=True` by default) and unwraps any `Tensor` argument to `.data` so a parameter never accidentally carries a `grad_fn`.
2. **`Module.__setattr__`** intercepts attribute assignment to separate learnable `Parameter`s (`_parameters`), child `Module`s (`_modules`), and ordinary attributes (plain tensors, ints, strings). Raising `AttributeError` before `super().__init__()` and `TypeError` on invalid overwrites matches PyTorch 2.15's safeguards against silent parameter loss.
3. **Deduplicated tree traversal.** Passing one `_seen` set through `named_parameters()` visits every tied parameter (or shared submodule's parameters) exactly once, so optimizers never double-step a tied weight and `to(target)` converts each parameter in place without breaking weight tying.
4. **Layers as plain forward passes.** `Linear` (`x @ weight.mT + bias`) and `Embedding` (`weight[indices]`) write zero backward code because `nabla`'s `MatmulBackward`, `AddBackward`, and `IndexBackward` already handle arbitrary batch shapes and repeated-index gradient accumulation.

## Reference solution (Python)

```python
class Parameter(Tensor):
    def __init__(self, data, requires_grad=True):
        raw = data.data if isinstance(data, Tensor) else data
        super().__init__(raw, requires_grad=requires_grad)


class Module:
    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})

    def __setattr__(self, name, value):
        params = self.__dict__.get("_parameters")
        mods = self.__dict__.get("_modules")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError("cannot assign parameters before Module.__init__() call")
            params[name] = value
            mods.pop(name, None)
        elif isinstance(value, Module):
            if mods is None:
                raise AttributeError("cannot assign module before Module.__init__() call")
            mods[name] = value
            params.pop(name, None)
        else:
            if params is not None and name in params:
                if value is not None:
                    raise TypeError(
                        f"cannot assign '{type(value).__name__}' as parameter '{name}' "
                        "(Parameter or None expected)"
                    )
                params[name] = None
            if mods is not None and name in mods:
                if value is not None:
                    raise TypeError(
                        f"cannot assign '{type(value).__name__}' as child module '{name}' "
                        "(Module or None expected)"
                    )
                mods[name] = None
        super().__setattr__(name, value)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def named_parameters(self, prefix="", _seen=None):
        if _seen is None:
            _seen = set()
        for name, param in self._parameters.items():
            if param is not None and param not in _seen:
                _seen.add(param)
                yield (f"{prefix}{name}" if prefix else name), param
        for name, mod in self._modules.items():
            if mod is not None:
                sub = f"{prefix}{name}." if prefix else f"{name}."
                yield from mod.named_parameters(prefix=sub, _seen=_seen)

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def to(self, target):
        for p in self.parameters():
            p.data = p.data.to(target)
            if p.grad is not None:
                p.grad = Tensor(p.grad.data.to(target), requires_grad=False)
        return self


class Linear(Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        rng = generator if generator is not None else random.Random(0)
        bound = 1.0 / math.sqrt(in_features)
        w_vals = [rng.uniform(-bound, bound) for _ in range(out_features * in_features)]
        self.weight = Parameter(
            dd.tensor(w_vals, dtype=dtype, device=device).reshape(out_features, in_features)
        )
        if bias:
            b_vals = [rng.uniform(-bound, bound) for _ in range(out_features)]
            self.bias = Parameter(dd.tensor(b_vals, dtype=dtype, device=device))
        else:
            self.bias = None

    def forward(self, x):
        out = x @ self.weight.mT
        if self.bias is not None:
            out = out + self.bias
        return out


class Embedding(Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        *,
        generator=None,
        dtype=dd.float64,
        device=None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        rng = generator if generator is not None else random.Random(0)
        vals = [rng.gauss(0.0, 1.0) for _ in range(num_embeddings * embedding_dim)]
        self.weight = Parameter(
            dd.tensor(vals, dtype=dtype, device=device).reshape(num_embeddings, embedding_dim)
        )

    def forward(self, indices):
        return self.weight[indices]
```

## Common mistakes

- **Defaulting `Parameter` to `requires_grad=False`** (`parameter_default_no_grad`): prevents layers from recording gradients unless callers manually opt in.
- **Skipping the pre-`__init__` check in `Module.__setattr__`** (`setattr_allows_before_init`): a subclass that forgets `super().__init__()` silently drops parameter registration instead of raising `AttributeError`.
- **Allowing a registered `Parameter` to be overwritten with a plain `Tensor`** (`setattr_allows_overwrite_param_with_tensor`): silently unregisters a weight instead of raising `TypeError`.
- **Omitting `_seen` deduplication in `named_parameters()`** (`named_params_no_dedup`): returns tied weights or shared submodules twice, causing optimizers to step them twice per iteration.
- **Dropping the dotted submodule prefix in `named_parameters()`** (`named_params_missing_prefix`): produces flat colliding names (`"weight"` instead of `"fc1.weight"`).
- **Clearing only direct `_parameters` in `zero_grad()`** (`zero_grad_skips_submodules`): leaves stale gradients on all child layers.
- **Converting `p.data` without converting `p.grad` in `to(target)`** (`to_drops_grad_cast`): leaves `.grad` on the old dtype or device after casting or moving the module.
- **Storing `Linear.weight` as `(in_features, out_features)`** (`linear_wrong_weight_shape`): breaks PyTorch's `(out_features, in_features)` convention.
- **Forgetting to add `self.bias` in `Linear.forward`** (`linear_forgets_bias`): silently ignores the learned bias parameter.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

`named_parameters()`, `parameters()`, `zero_grad()`, and `to(target)` each traverse the module tree once in $O(M + P)$ time for $M$ submodules and $P$ parameters. `Linear.forward` performs one matrix multiplication plus an $O(\text{out\_features})$ broadcast bias add; `Embedding.forward` gathers `indices.numel()` rows of length `embedding_dim`.

## In the wild

PyTorch 2.15 organizes these four classes across four files in `torch/nn/`:

- **`torch/nn/parameter.py`**: `Parameter` overrides `__new__` (rather than `__init__`) on `torch.Tensor` with `requires_grad=True` by default and explicitly stays `requires_grad=True` even inside a `torch.no_grad()` block.
- **`torch/nn/modules/module.py`**: `Module.__setattr__` routes `Parameter`s into `_parameters`, child `Module`s into `_modules`, and non-learnable state into `_buffers`, raising `AttributeError` before `Module.__init__()` and `TypeError` on wrong-type overwrites. `Module._named_members` maintains a `memo` set (`remove_duplicate=True`) to deduplicate shared parameters and modules.
- **`torch/nn/modules/linear.py`** (`Linear.reset_parameters`): initializes `weight` via `init.kaiming_uniform_(self.weight, a=math.sqrt(5))`, which equals `uniform(-1 / sqrt(in_features), 1 / sqrt(in_features))`, and initializes `bias` from the exact same `[-1 / sqrt(in_features), 1 / sqrt(in_features)]` range.
- **`torch/nn/modules/sparse.py`** (`Embedding.reset_parameters`): initializes `weight` from $\mathcal{N}(0, 1)$ via `init.normal_(self.weight)` and zeroes `padding_idx` if provided.
