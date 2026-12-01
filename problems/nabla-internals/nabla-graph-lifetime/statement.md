After this lesson your engine frees each node's saved tensors immediately after that node's backward pass completes, refuses a second backward through freed saved tensors unless `retain_graph=True` was specified, and matches PyTorch 2.15's distinction between stateful and stateless nodes. This is the second lesson of the engine and lifetime group.

## What is already in your file

Your file already defines:

- `Node` (with `self._saved = ()`, `self._freed = False`, `save_for_backward`, and `saved_tensors`).
- `Tensor.backward(gradient=None, retain_graph=None, create_graph=False)`, which defaults `retain_graph` to `False` when `retain_graph is None` (for `create_graph=False`) and forwards it to `Engine.backward`.
- `Engine.backward` and `Engine._run_ready_queue`, which already accept `retain_graph=False`.

Search the file for `# ---- nabla-graph-lifetime ----`: your new stub `Node.release_variables` sits inside `Node`. You also extend two existing methods (`Node.saved_tensors` and `Engine._run_ready_queue`), which stay complete in your starter with `# nabla-graph-lifetime` stub lines to replace.

## Mental model

During a forward pass through a deep network, backward nodes save activations needed for their local derivatives (`MulBackward` saves its inputs, `ExpBackward` saves its output, `MatmulBackward` saves both operands). Those saved activations dominate training memory.

If the engine kept every saved tensor alive until the caller dropped the loss tensor, peak memory would stay high throughout the backward pass. Instead, PyTorch frees saved tensors **eagerly, one node at a time**:

1. Right after `node.apply(*slots)` returns, if `retain_graph` is `False`, the engine calls `node.release_variables()`.
2. `release_variables()` clears `node._saved` to `()` (dropping strong references so the tensors can be garbage-collected immediately) and sets `node._freed = True`.
3. `Node.saved_tensors` checks `self._freed` before returning any tensors. If the node was already freed, it raises PyTorch's `RuntimeError`.
4. `AccumulateGrad` sinks are never freed: a leaf tensor keeps its cached `_grad_accumulator` across fresh forward passes, and each `backward()` call continues accumulating into `leaf.grad`.

Notice a key consequence of placing the `_freed` guard inside `Node.saved_tensors` rather than inside the engine loop: **stateless nodes** (`AddBackward`, `SubBackward`, `NegBackward`, `SumBackward`) never read `self.saved_tensors` inside `apply`, so a second `backward()` through a purely stateless graph still succeeds and accumulates gradients, exactly as in PyTorch 2.15. **Stateful nodes** (`MulBackward`, `DivBackward`, `ExpBackward`, `MatmulBackward`, or any custom `Function` that calls `ctx.save_for_backward`) read `self.saved_tensors` and raise `RuntimeError` on a second pass unless `retain_graph=True` kept their buffers alive.

> [!CHECK Suppose a shared hidden state `h = x * w` feeds two losses `l1 = (h * 2.0).sum()` and `l2 = (h * 3.0).sum()`. What happens if you call `l1.backward()` followed by `l2.backward()`, versus `l1.backward(retain_graph=True)` followed by `l2.backward()`?]
> Without `retain_graph=True`, `l1.backward()` runs `MulBackward(h)` and frees its saved tensors `(x, w)`. When `l2.backward()` reaches `MulBackward(h)`, `self.saved_tensors` raises `RuntimeError`. Passing `retain_graph=True` on `l1.backward()` keeps `(x, w)` alive so `l2.backward()` succeeds, accumulates both losses' gradients into `x.grad` and `w.grad`, and then frees the graph because `l2.backward()` defaults to `retain_graph=False`.

## Specification

Write `Node.release_variables` and update `Node.saved_tensors` and `Engine._run_ready_queue`.

```python
class Node:
    @property
    def saved_tensors(self): ...

    def release_variables(self): ...

class Engine:
    @staticmethod
    def _run_ready_queue(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ): ...
```

### `Node.release_variables(self)`

- Clears `self._saved` to `()` so saved tensor references are released immediately.
- Marks the node as released by setting `self._freed = True`.

### `Node.saved_tensors`

- If `self._freed` is true, raises `RuntimeError` with a message matching PyTorch's error (containing `"second time"` and `"freed"`, e.g. `"Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Specify retain_graph=True if you need to backward through the graph a second time."`).
- Otherwise returns the tuple of tensors previously stored by `save_for_backward`.

### `Engine._run_ready_queue`

- Immediately after `grads_out = node.apply(*slots)` returns for a non-`AccumulateGrad` node, if `not retain_graph` and the node has `release_variables`, invokes `node.release_variables()` before moving on to the next node in `ReadyQueue`.
- When `retain_graph` is true, leaves every node's saved tensors intact (`_freed` remains `False`, `_saved` remains populated).
- Never calls `release_variables()` on `AccumulateGrad` sinks, and never blocks a stateless node from running again if its `apply` does not access `saved_tensors`.

## Example (faded)

Compare stateful vs. stateless graphs on `x = [2.0, 3.0]` in float64:

1. **Stateful `y = (x * x).sum()`:**
   - First `y.backward(retain_graph=True)`: `x.grad` becomes `[4.0, 6.0]`, and `MulBackward._freed` stays `False`.
   - Second `y.backward(retain_graph=False)`: `x.grad` accumulates to `[8.0, 12.0]`, and `MulBackward.release_variables()` sets `_saved = ()` and `_freed = True`.
   - Third `y.backward()`: `MulBackward.apply` reads `self.saved_tensors` and raises `RuntimeError`.
2. **Stateless `y_add = (x_add + 5.0).sum()` (your turn):**
   - For `x_add = [1.0, 2.0]`, trace what happens on two consecutive `y_add.backward()` calls (both with default `retain_graph=False`): what is `AddBackward._freed` after the first call, why does the second call succeed without raising, and what is `x_add.grad` after the second call? (You should obtain `[2.0, 2.0]`.)

## Constraints

- Gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`).
- A node's saved tensors must be cleared (`_saved == ()`) immediately after its own `apply` completes when `retain_graph=False`, before earlier nodes in the chain run.
- Repeated `backward()` through stateless nodes (`AddBackward`, `SubBackward`, `NegBackward`) must succeed and accumulate into leaf `.grad`, matching PyTorch 2.15.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

In large transformers and RNNs, saved activations for backward often consume several times more memory than the model parameters themselves. Paired with newest-first `ReadyQueue` execution, eager per-node `release_variables()` drops each layer's saved tensors as soon as its local VJP finishes, reclaiming memory continuously during backward instead of holding the entire graph until the end of the step.
