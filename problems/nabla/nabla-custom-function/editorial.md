## The idea

`Function` turns user-defined `(forward, backward)` pairs into first-class graph nodes without coupling user code to `Engine` internals:

1. **`FunctionContext` delegates tensor storage to the node.** Tensors passed to `ctx.save_for_backward(*tensors)` are stored via `node.save_for_backward(*tensors)` and read back through `ctx.saved_tensors`. That single indirection ensures custom functions automatically inherit graph freeing (`nabla-graph-lifetime`) and in-place version checking (`nabla-version-counters`) in `nabla-internals`, while non-tensor configuration (`ctx.scale`, `ctx.dim`) lives as ordinary Python attributes on `ctx`.
2. **Disabling recording inside `forward`.** Inside `cls.forward(ctx, *args)`, the user may call `nabla` operations such as `sigmoid(x)` to compute helper quantities. Setting `_grad_enabled = False` inside `try ... finally` prevents those internal operations from recording a duplicate graph, and guarantees `_grad_enabled` is restored even if `forward` raises an exception.
3. **Positional argument alignment and un-broadcasting.** `CustomFunctionNode` builds one `Edge` and one metadata entry per positional argument in `args`, inserting `Edge(None, 0)` and `None` for non-`Tensor` arguments. During backward, `apply` normalizes a bare return value into a 1-tuple, verifies `len(grads) == len(self.next_edges)` (raising `RuntimeError` on mismatch), and calls `sum_to_size(g, meta.shape)` on any gradient whose shape differs from the saved `InputMetadata` so custom functions on broadcast inputs work out of the box.
4. **Multi-output and non-floating outputs.** After `forward` returns, `Function.apply` sets `node.num_inputs = len(outputs)` and assigns `output_nr = idx` on each floating-point `Tensor` output when `need_grad` is true. Non-floating `Tensor` outputs (`int64`, `bool`) stay `requires_grad=False` (with `grad_fn=None`), and non-`Tensor` outputs are returned untouched.

## Reference solution (Python)

```python
class FunctionContext:
    def __init__(self, node):
        self._node = node

    def save_for_backward(self, *tensors):
        self._node.save_for_backward(*tensors)

    @property
    def saved_tensors(self):
        return self._node.saved_tensors


class CustomFunctionNode(Node):
    def __init__(self, fn_cls, ctx, args, num_outputs):
        next_edges = tuple(_make_edge(a) if isinstance(a, Tensor) else Edge(None, 0) for a in args)
        input_metadata = tuple(
            InputMetadata(a.shape, a.dtype, a.device) if isinstance(a, Tensor) else None
            for a in args
        )
        super().__init__(
            next_edges=next_edges,
            input_metadata=(),
            num_inputs=num_outputs,
        )
        self._fn_cls = fn_cls
        self._ctx = ctx
        self._full_metadata = input_metadata

    def apply(self, *grad_outputs):
        grads = self._fn_cls.backward(self._ctx, *grad_outputs)
        if not isinstance(grads, tuple):
            grads = (grads,)
        if len(grads) != len(self.next_edges):
            raise RuntimeError(
                f"{self._fn_cls.__name__}.backward returned {len(grads)} gradients, "
                f"expected {len(self.next_edges)}"
            )
        out = []
        for g, meta in zip(grads, self._full_metadata):
            if g is not None and meta is not None and g.shape != meta.shape:
                g = sum_to_size(g, meta.shape)
            out.append(g)
        return tuple(out)


class Function:
    @staticmethod
    def forward(ctx, *args):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError

    @classmethod
    def apply(cls, *args):
        global _grad_enabled
        need_grad = _grad_enabled and any(isinstance(a, Tensor) and a.requires_grad for a in args)
        node = CustomFunctionNode(cls, None, args, num_outputs=1)
        ctx = FunctionContext(node)
        node._ctx = ctx
        prev = _grad_enabled
        _grad_enabled = False
        try:
            raw_out = cls.forward(ctx, *args)
        finally:
            _grad_enabled = prev
        multi = isinstance(raw_out, tuple)
        outputs = raw_out if multi else (raw_out,)
        node.num_inputs = len(outputs)
        wrapped = []
        for idx, item in enumerate(outputs):
            if isinstance(item, Tensor):
                if need_grad and item.dtype.is_floating_point:
                    wrapped.append(Tensor(item.data, requires_grad=True, grad_fn=node, output_nr=idx))
                else:
                    wrapped.append(Tensor(item.data, requires_grad=False))
            else:
                wrapped.append(item)
        return tuple(wrapped) if multi else wrapped[0]
```

## Common mistakes

- **Forgetting to disable `_grad_enabled` during `forward`** (`forgets_disable_grad_in_forward`): leaks internal `grad_fn` graph nodes inside `forward` instead of running with recording disabled.
- **Restoring `_grad_enabled` without `try ... finally`** (`forgets_restore_grad_on_exception`): if `forward` raises an exception, `_grad_enabled` stays `False` permanently, silently disabling autograd for all subsequent operations.
- **Dropping non-`Tensor` arguments from `next_edges`** (`drops_nontensor_args_from_edges`): misaligns argument indices when a scalar or flag precedes a `Tensor` argument.
- **Attaching `grad_fn` to non-floating `Tensor` outputs** (`attaches_grad_to_int_output`): violates the rule that only floating-point tensors require grad when a custom op returns both a float tensor and an `int64` index or `bool` mask.
- **Hardcoding `output_nr=0` or `num_inputs=1` for multi-output functions** (`breaks_multi_output_slots`): drops or mixes gradients across outputs whenever a custom `Function` returns a tuple of tensors.
- **Not storing saved tensors on the backing node** (`forgets_save_for_backward`): causes `ctx.saved_tensors` to return an empty tuple inside `backward`.
- **Not wrapping a bare `Tensor` returned by `backward`** (`forgets_wrap_single_backward_return`): crashes on 1-input custom functions (like `Silu`) that return `grad_x` instead of `(grad_x,)`.
- **Omitting the backward arity check** (`skips_backward_arity_check`): fails to raise `RuntimeError` when `backward` returns too few or too many gradients.
- **Skipping `sum_to_size` un-broadcasting in `CustomFunctionNode.apply`** (`skips_sum_to_size_unbroadcast`): leaves a broadcast-shaped gradient on a smaller input tensor.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

`Function.apply` adds $O(A + O)$ metadata overhead for $A$ positional arguments and $O$ outputs, independent of tensor sizes. `CustomFunctionNode.apply` adds $O(A)$ dispatch overhead plus `sum_to_size` only on inputs whose gradient shape differs from the forward input shape.

## In the wild

In PyTorch 2.15, `torch/autograd/function.py` implements the public extension API through `FunctionCtx`, `BackwardCFunction`, `FunctionMeta`, `_SingleLevelFunction`, and `Function`:

- **Verified in `torch/autograd/function.py` (PyTorch 2.15.0):** `FunctionMeta.__init__` dynamically creates a per-subclass backward node type (`name + "Backward"`, inheriting from `BackwardCFunction`), while `_SingleLevelFunction` mixes in `_C._FunctionBase` and `FunctionCtx` (whose comment notes `# Formerly known as: _ContextMethodMixin`). `FunctionCtx` exposes `save_for_backward(*tensors)`, `saved_tensors`, `mark_non_differentiable(*args)`, and `needs_input_grad`.
- **The same.** Both designs run `forward` with autograd recording disabled, pass a `ctx` object that stores saved tensors on the backward node (so version counters and freeing work uniformly), wrap multiple outputs under one shared backward node with distinct `output_nr` slots, and check that `backward` returns one gradient (or `None`) per `forward` argument.
- **Different.** PyTorch's `FunctionCtx` also provides `mark_non_differentiable(*tensors)` for floating-point outputs that should not receive gradients, `mark_dirty(*tensors)` for in-place custom ops, `@once_differentiable`, `setup_context` (separating `forward` from context setup for `torch.func` / `vmap`), and `jvp` for forward-mode AD. `nabla` keeps the core `(forward, backward, save_for_backward)` contract so the entire mechanism fits in under 60 lines.
