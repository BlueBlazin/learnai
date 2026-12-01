After this lesson any user can extend your autodiff engine with new differentiable operations by subclassing `Function` with `forward` and `backward` static methods and invoking `MyOp.apply(*args)`, without modifying the engine itself. This is the second lesson of the nonlinearities, custom functions, and RNN milestone group.

## What is already in your file

Your file already defines `Node` (with `save_for_backward`, `saved_tensors`, `next_edges`, `num_inputs`), `Edge(function, input_nr)`, `InputMetadata`, `_make_edge`, `_grad_enabled`, `sum_to_size`, `Tensor` (with `output_nr` and `dtype.is_floating_point`), `sigmoid`, and `gradcheck`.

Search the file for `# ---- nabla-custom-function ----`: all three class stubs (`FunctionContext`, `CustomFunctionNode`, and `Function`) sit together in one place near the end of the file.

## Mental model

So far every operation in `nabla` has paired a hand-wired forward function with a dedicated `Node` subclass. A real autodiff engine needs a public extension point so users can plug in fused kernels, straight-through estimators, or custom math without touching engine internals.

Three small classes split the responsibilities cleanly:

1. **`FunctionContext` (`ctx`)** is the per-call scratchpad passed into `forward(ctx, *args)` and later back into `backward(ctx, *grad_outputs)`. Calling `ctx.save_for_backward(*tensors)` forwards to the backing `CustomFunctionNode` so tensors participate in the graph's saved-tensor lifecycle (and later version checking), while ordinary non-tensor state (scalars, flags, shapes) is stored directly as attributes like `ctx.scale = 2.0`.
2. **`CustomFunctionNode`** bridges the user's `Function` subclass to `Engine`. Every positional argument in `args` gets one slot in `next_edges` and one entry in `_full_metadata`: `Tensor` arguments record `_make_edge(a)` and `InputMetadata`, while non-`Tensor` arguments (such as a Python `float` or `int`) record `Edge(None, 0)` and `None`. Keeping all slots aligned ensures that returning `(gx, None)` from `backward` routes `gx` to the exact `Tensor` argument even when non-`Tensor` arguments come first.
3. **`Function.apply(*args)`** orchestrates the call: it runs `cls.forward(ctx, *args)` with `_grad_enabled = False` inside a `try ... finally` block so operations inside `forward` do not build a redundant internal graph and exceptions always restore `_grad_enabled`. It then sets `node.num_inputs = len(outputs)` and attaches the single `node` (with `output_nr = idx`) to each floating-point `Tensor` output whenever any `Tensor` input requires grad and `_grad_enabled` was true before the call. Non-floating `Tensor` outputs (such as `int64` indices or `bool` masks) stay non-differentiable (`requires_grad=False`), and non-`Tensor` outputs pass through untouched.

![MyOp.apply runs forward with grad disabled, saves tensors on ctx, attaches one CustomFunctionNode to differentiable outputs, and dispatches backward through ctx.](assets/custom-function-flow.svg)

> [!CHECK Suppose `class ShiftScale(Function)` has signature `forward(ctx, scale, x)` where `scale` is a Python float `3.0` and `x` is a `Tensor` with `requires_grad=True`. What must `CustomFunctionNode.next_edges` contain, and what tuple must `ShiftScale.backward(ctx, grad_out)` return?]
> `next_edges` must have length 2: `(Edge(None, 0), _make_edge(x))`, preserving the exact argument positions. `backward` must therefore return a 2-tuple `(None, grad_out * ctx.scale)` so `None` aligns with `scale` and the tensor gradient routes to `x`.

## Specification

Write `FunctionContext`, `CustomFunctionNode`, and `Function`.

```python
class FunctionContext:
    def __init__(self, node): ...
    def save_for_backward(self, *tensors): ...
    @property
    def saved_tensors(self): ...

class CustomFunctionNode(Node):
    def __init__(self, fn_cls, ctx, args, num_outputs): ...
    def apply(self, *grad_outputs): ...

class Function:
    @staticmethod
    def forward(ctx, *args): ...
    @staticmethod
    def backward(ctx, *grad_outputs): ...
    @classmethod
    def apply(cls, *args): ...
```

### `FunctionContext`

- Stores a reference to its backing `CustomFunctionNode` while allowing callers to attach arbitrary Python attributes for non-tensor state.
- `save_for_backward(*tensors)` forwards tensor storage to the backing node.
- `saved_tensors` (read-only property) exposes the tuple stored on the backing node.

### `CustomFunctionNode(Node)`

- `__init__(self, fn_cls, ctx, args, num_outputs)`:
  - Records one outgoing edge per positional argument in `args`: a real graph edge for each `Tensor` argument and an empty edge `Edge(None, 0)` for each non-`Tensor` argument.
  - Records per-argument shape/dtype/device metadata (`InputMetadata` for `Tensor` arguments, `None` for non-`Tensor` arguments) and initializes `num_inputs` to `num_outputs`. Leave the base `Node`'s `input_metadata` empty so the engine does not reject `None` entries in mixed-argument calls, and handle shape reduction inside `apply`.
- `apply(self, *grad_outputs)`:
  - Invokes the subclass's `backward` method with the saved `ctx` and `*grad_outputs`.
  - Normalizes any non-tuple return value (a bare `Tensor` or bare `None`) into a 1-tuple.
  - Validates that the number of returned gradients equals the number of positional forward arguments (`len(self.next_edges)`), raising `RuntimeError` if too few or too many gradients are returned.
  - Un-broadcasts every non-`None` tensor gradient whose shape differs from its corresponding forward input shape via `sum_to_size`, and returns the resulting tuple of gradients.

### `Function`

- `forward(ctx, *args)` and `backward(ctx, *grad_outputs)` are `@staticmethod` abstract hooks raising `NotImplementedError`.
- `apply(cls, *args)` is a `@classmethod` enforcing five invariants:
  1. **Grad-tracking decision:** outputs track gradients if and only if `_grad_enabled` was true on entry and at least one `Tensor` argument in `args` has `requires_grad=True`.
  2. **Context and node lifecycle:** constructs the `CustomFunctionNode` and its linked `FunctionContext` before invoking `forward` so `ctx.save_for_backward` writes directly onto the node.
  3. **Exception-safe recording suppression:** disables global `_grad_enabled` while `cls.forward(ctx, *args)` runs and always restores the previous value even if `forward` raises an exception.
  4. **Output wrapping and multi-output slots:** treats a `tuple` return from `forward` as multiple outputs and any other return as a single output, sets `node.num_inputs` to the output count, and wraps each output at slot `idx`:
     - Floating-point `Tensor` outputs when tracking gradients become new `Tensor`s with `requires_grad=True`, `grad_fn=node`, and `output_nr=idx`.
     - Any other `Tensor` output (when not tracking gradients, or when non-floating such as `int64` or `bool`) becomes a fresh non-differentiable `Tensor` with `requires_grad=False` and `grad_fn=None` (even if `forward` returned an input tensor unchanged).
     - Non-`Tensor` outputs pass through untouched.
  5. **Return shape:** returns a `tuple` of wrapped outputs if `forward` returned a `tuple`, otherwise the single wrapped output.

## Example

**Faded example: custom `Silu` and multi-output `SumDiff` in float64.**

1. **`Silu(x) = x * sigmoid(x)` (single input, single output):**
   - `forward(ctx, x)` computes `s = sigmoid(x)` (with `_grad_enabled == False`, so `s.grad_fn` is `None`), saves `(x, s)` via `ctx.save_for_backward(x, s)`, and returns `Tensor(x.data * s.data)`.
   - On `x = [-1.0, 0.0, 2.0]`, `Silu.apply(x)` produces `[-0.268941, 0.0, 1.761594]`.
   - `backward(ctx, grad_out)` unpacks `x, s = ctx.saved_tensors` and returns the bare tensor `grad_out * (s * (1.0 + x * (1.0 - s)))`. Verify on `x` that `Silu.apply(x).sum().backward()` yields `x.grad = [0.072329, 0.5, 1.090784]` and passes `gradcheck`.
2. **`SumDiff(a, b) -> (a + b, a - b)` (multi-output):**
   - `s, d = SumDiff.apply(a, b)` shares one `CustomFunctionNode` with `num_inputs = 2` and `output_nr = (0, 1)`.
   - On `a = [1.0, 2.0]`, `b = [3.0, -1.0]`, work out `(a.grad, b.grad)` for `((s * 2.0).sum() + (d * 5.0).sum()).backward()` by hand, then confirm your code produces `a.grad = [7.0, 7.0]` and `b.grad = [-3.0, -3.0]`.

## Constraints

- Custom single-output, mixed-argument, broadcast, and multi-output `Function` subclasses are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and verified with `gradcheck`.
- `forward` must run with `_grad_enabled == False`, and `_grad_enabled` must be restored even when `forward` raises an exception.
- Returning the wrong number of gradients from `backward` must raise `RuntimeError`.
- Calling `CustomFunctionNode.apply` under `_grad_enabled = True` with a differentiable `backward` implementation must return differentiable `Tensor` outputs.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every custom Triton, CUDA, or Metal kernel integrated into PyTorch (FlashAttention, fused RMSNorm, quantized linear layers, gradient checkpointing) plugs into autograd through `torch.autograd.Function`. Disabling recording inside `forward`, preserving non-tensor argument slots, and supporting multi-output nodes with `output_nr` are the exact mechanics that let hand-written backward kernels compose seamlessly with the rest of the computation graph.
