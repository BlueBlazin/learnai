## The idea

Autograd graph recording is controlled at two granularities:

1. **Scope granularity (`set_grad_enabled`, `no_grad`, `enable_grad`).** All three manipulate the single `_grad_enabled` flag using a save-set-restore stack discipline (`prev = _grad_enabled; _grad_enabled = bool(mode); try: yield finally: _grad_enabled = prev`). Because each entry saves its own local `prev`, arbitrary nesting and exception unwinding automatically restore the exact enclosing state.
2. **Tensor granularity (`detach`, `requires_grad_`).** `detach()` builds a fresh leaf `Tensor` over a zero-copy `dyad` view of `self.data` with `requires_grad=False` and `grad_fn=None`, cutting backward edges without duplicating memory while preserving the shared `Storage` and its `_version` counter. `requires_grad_` mutates a leaf tensor's flag in place while enforcing PyTorch's two structural invariants: non-leaf tensors cannot have their flag turned off (their `requires_grad` is derived from `grad_fn`), and non-floating-point tensors cannot require gradients.

## Reference solution (Python)

```python
class Tensor:
    def detach(self):
        view = self.data.as_strided(
            self.data.shape, self.data.stride(), self.data.storage_offset()
        )
        return Tensor(view, requires_grad=False)

    def requires_grad_(self, requires_grad=True):
        requires_grad = bool(requires_grad)
        if requires_grad == self.requires_grad:
            return self
        if not self.is_leaf:
            raise RuntimeError(
                "you can only change requires_grad flags of leaf variables. "
                "If you want to use a computed variable in a subgraph that doesn't require "
                "differentiation use var_no_grad = var.detach()."
            )
        if requires_grad and not self.dtype.is_floating_point:
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        self.requires_grad = requires_grad
        return self


def is_grad_enabled():
    return _grad_enabled


@contextlib.contextmanager
def set_grad_enabled(mode):
    global _grad_enabled
    prev = _grad_enabled
    _grad_enabled = bool(mode)
    try:
        yield
    finally:
        _grad_enabled = prev


def no_grad():
    return set_grad_enabled(False)


def enable_grad():
    return set_grad_enabled(True)
```

## Common mistakes

- **Hard-coding `_grad_enabled = True` on `no_grad` exit** (`no_grad_forces_true_on_exit`): exiting an inner `with no_grad():` re-enables gradients inside an enclosing `with no_grad():`.
- **Failing to restore `False` on `enable_grad` exit** (`enable_grad_fails_to_restore_false`): exiting `with enable_grad():` inside `with no_grad():` leaves gradients turned on for the rest of the outer block.
- **Missing `try ... finally` in `set_grad_enabled`** (`context_manager_not_exception_safe`): an exception inside `with no_grad():` leaks `_grad_enabled = False` to all subsequent code.
- **Cloning `self.data` inside `detach()`** (`detach_clones_storage`): allocates a redundant buffer and breaks shared storage and shared `_version` counter tracking.
- **Keeping `grad_fn` or `requires_grad=True` in `detach()`** (`detach_keeps_grad_fn`): fails to stop gradient flow across the detach boundary.
- **Returning a new tensor from `requires_grad_`** (`requires_grad_returns_new_tensor`): breaks the PyTorch trailing-underscore in-place contract (`t.requires_grad_(True) is t`).
- **Allowing `requires_grad_(False)` on a non-leaf tensor** (`requires_grad_allows_non_leaf_false`): leaves a tensor with a live `grad_fn` claiming `requires_grad=False`.
- **Allowing `requires_grad_(True)` on `int64` or `bool` tensors** (`requires_grad_allows_int64`): violates the floating-point differentiability rule.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

Every operation in this lesson runs in $O(1)$ time and $O(1)$ extra memory. `detach()` creates only a lightweight metadata view over the existing `Storage`, never copying tensor elements.

## In the wild

PyTorch 2.15 implements these controls across Python and C++:

- **`torch/autograd/grad_mode.py`**: defines `class no_grad(_NoParamDecoratorContextManager)`, `class enable_grad(_NoParamDecoratorContextManager)`, and `class set_grad_enabled(_DecoratorContextManager)`. Each `__enter__` records `self.prev = torch.is_grad_enabled()` and calls `torch.set_grad_enabled(...)`; `__exit__` restores `torch.set_grad_enabled(self.prev)`.
- **`c10/core/GradMode.h`** (re-exported by `torch/csrc/autograd/grad_mode.h`): defines the thread-local `GradMode::is_enabled()`, `GradMode::set_enabled(bool)`, and the RAII guard `AutoGradMode` (which saves `prev_mode` on construction and restores it in `~AutoGradMode()`).
- **`torch/csrc/autograd/variable.h`**: defines `AutogradMeta::set_requires_grad(bool requires_grad, at::TensorImpl* self_impl)` (checking `isDifferentiableType`, which permits floating-point and complex dtypes) and `requires_grad()` returning `requires_grad_ || grad_fn_`. `detach()` creates a new `TensorImpl` sharing the same `Storage` and `VersionCounter` with no `AutogradMeta` history.

**The same.** Both engines use save-and-restore guards for grad mode, make `detach()` a zero-copy view sharing storage and version counter, and enforce leaf-only and differentiable-dtype checks in `requires_grad_`.

**Different.** PyTorch's `GradMode` state is thread-local (and its Python wrappers subclass `_DecoratorContextManager` so they also work as function decorators, plus `torch.inference_mode` additionally disables version counting), whereas `nabla` uses a single module-level `_grad_enabled` flag for single-threaded clarity.
