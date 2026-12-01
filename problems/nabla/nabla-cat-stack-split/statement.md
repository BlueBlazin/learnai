After this lesson your engine differentiates tensor joining (`cat` and `stack`) and multi-output splitting (`Tensor.split`, `Tensor.unbind`, and the provided `Tensor.chunk`), exercising the multi-slot `Edge(function, input_nr)` and `output_nr` machinery built in the opening lesson. This is the final lesson of the matrix products, indexing, and multi-output nodes group.

## What is already in your file

Your file already defines `Node` (including `num_inputs`), `Edge(function, input_nr)`, `InputMetadata`, `_make_edge` (which sets `Edge(tensor.grad_fn, tensor.output_nr)`), `_grad_enabled`, `Engine._run_topo` (which allocates a `node.num_inputs`-slot buffer per node and calls `node.apply(*slots)`), `Tensor` (with `output_nr`), `zeros`, `gradcheck`, and `dyad`'s `dd.cat`, `dd.stack`, `Tensor.split`, and `Tensor.unbind`.

This lesson also provides one forwarding method on `Tensor` (already complete in your file): `Tensor.chunk(self, chunks, dim=0)`, which validates `chunks` and delegates to `self.split(..., dim=dim)`.

Search the file for `# ---- nabla-cat-stack-split ----`: your stubs sit in two places (`Tensor.split` and `Tensor.unbind`, and `CatBackward`, `StackBackward`, `SplitBackward`, `UnbindBackward`, `cat`, `stack`).

## Mental model

Joining and splitting are exact duals of each other:

| forward | backward node | backward VJP (in differentiable `nabla` ops) | `num_inputs` |
|---|---|---|---|
| `cat(tensors, dim)` | `CatBackward` | `grad.split(self.sizes, dim=self.dim)` | `1` (many `next_edges`) |
| `stack(tensors, dim)` | `StackBackward` | `grad.unbind(dim=self.dim)` | `1` (many `next_edges`) |
| `x.split(split_size, dim)` | `SplitBackward` | replace `None` slots with `zeros`, then `cat(filled, dim=self.dim)` | `len(pieces)` (`1` `next_edge`) |
| `x.unbind(dim)` | `UnbindBackward` | replace `None` slots with `zeros`, then `stack(filled, dim=self.dim)` | `len(pieces)` (`1` `next_edge`) |

Notice the symmetry: `cat` takes $k$ tensors and produces $1$ tensor (so `CatBackward` has $k$ outgoing `next_edges` and $1$ incoming gradient slot), while `split` takes $1$ tensor and produces $k$ tensors (so `SplitBackward` has $1$ outgoing `next_edge` and $k$ incoming gradient slots). The same duality holds between `stack` (adds a new axis) and `unbind` (removes an existing axis).

**Why `split` and `unbind` create ONE shared node.** When `p0, p1, p2 = x.split([2, 1, 2], dim=1)` runs, all three pieces share the exact same `SplitBackward` instance with `num_inputs = 3`, distinguished only by `output_nr = 0, 1, 2`. Whenever a downstream op consumes `p2`, `_make_edge(p2)` records `Edge(node, 2)`. During `backward()`, `Engine._run_topo` collects gradients into `slots = [slot0, slot1, slot2]`, summing fan-out within each slot, and invokes `node.apply(*slots)` once.

![Three split pieces share one SplitBackward node with distinct output_nr slots; unused output 1 sends None, filled with zeros before concatenating.](assets/split-multi-output.svg)

If the caller computes a loss using only `p0` and `p2` (leaving `p1` unused), slot `1` arrives at `SplitBackward.apply` as `None`. Replacing every `None` slot with `zeros(shape, dtype=self.dtype, device=self.device)` before calling `cat` (or `stack` in `UnbindBackward`) produces the exact zero gradient for unused pieces. And because `CatBackward`, `StackBackward`, `SplitBackward`, and `UnbindBackward` all call differentiable `nabla` ops (`split`, `unbind`, `cat`, `stack`), calling `apply` with `_grad_enabled = True` preserves higher-order differentiability automatically.

> [!CHECK Suppose `x` has shape `(2, 5)`, `p0, p1, p2 = x.split([2, 1, 2], dim=1)`, and the loss is `(p0 * 2.0).sum() + (p0 * 3.0).sum() + (p2 * 7.0).sum()` (leaving `p1` unused). What arguments does `SplitBackward.apply` receive, and what is `x.grad`?]
> `SplitBackward.apply` is called once with three arguments `(g0, None, g2)`: fan-out on `p0` sums into slot `0` (`g0` of shape `(2, 2)` filled with `5.0`), unused `p1` leaves slot `1` as `None`, and `p2` delivers `g2` of shape `(2, 2)` filled with `7.0` to slot `2`. Filling slot `1` with zeros of shape `(2, 1)` and concatenating along `dim=1` gives `x.grad = [[5, 5, 0, 7, 7], [5, 5, 0, 7, 7]]`.

## Specification

Write `CatBackward`, `StackBackward`, `SplitBackward`, `UnbindBackward`, `cat`, `stack`, `Tensor.split`, and `Tensor.unbind`.

```python
class Tensor:
    def split(self, split_size, dim=0): ...
    def unbind(self, dim=0): ...

def cat(tensors, dim=0): ...
def stack(tensors, dim=0): ...

class CatBackward(Node):
    def __init__(self, tensors, dim): ...
    def apply(self, grad): ...

class StackBackward(Node):
    def __init__(self, tensors, dim): ...
    def apply(self, grad): ...

class SplitBackward(Node):
    def __init__(self, x, dim, piece_shapes): ...
    def apply(self, *grad_outputs): ...

class UnbindBackward(Node):
    def __init__(self, x, dim, piece_shapes): ...
    def apply(self, *grad_outputs): ...
```

### Forward functions and methods

- **`cat(tensors, dim=0)`**: accepts any sequence or iterable of `Tensor`s (convert to `tuple`), concatenates with `dd.cat([t.data for t in tensors], dim=dim)`, and when `_grad_enabled` and `any(t.requires_grad for t in tensors)` are true, normalizes `dim % out_data.ndim` and attaches `CatBackward(tensors, norm_dim)`. Otherwise returns `requires_grad=False`.
- **`stack(tensors, dim=0)`**: accepts any sequence or iterable of `Tensor`s, stacks with `dd.stack([t.data for t in tensors], dim=dim)`, and when `_grad_enabled` and `any(t.requires_grad for t in tensors)` are true, normalizes `dim % out_data.ndim` and attaches `StackBackward(tensors, norm_dim)`. Otherwise returns `requires_grad=False`.
- **`Tensor.split(self, split_size, dim=0)`**: calls `self.data.split(split_size, dim=dim)` (supporting both an integer chunk size with uneven final piece and a sequence of explicit sizes). When `_grad_enabled and self.requires_grad`, normalizes `dim % self.ndim`, constructs **one** `SplitBackward(self, norm_dim, piece_shapes)` where `piece_shapes = tuple(p.shape for p in pieces_data)`, and returns a tuple of `Tensor(p, requires_grad=True, grad_fn=node, output_nr=i)` for `i, p in enumerate(pieces_data)`. Otherwise returns a tuple of non-differentiable `Tensor`s.
- **`Tensor.unbind(self, dim=0)`**: calls `self.data.unbind(dim=dim)`. When `_grad_enabled and self.requires_grad`, normalizes `dim % self.ndim`, constructs **one** `UnbindBackward(self, norm_dim, piece_shapes)`, and returns a tuple of `Tensor(p, requires_grad=True, grad_fn=node, output_nr=i)`. Otherwise returns a tuple of non-differentiable `Tensor`s.

### Backward nodes

None of the four nodes saves forward tensor values (only shapes, sizes, axis, dtype, and device). All four use differentiable `nabla` operations inside `apply` so calling `apply` with `_grad_enabled = True` preserves differentiability.

- **`CatBackward(tensors, dim)`**: records `next_edges` and `input_metadata` for **every** tensor in `tensors` (in order, including non-grad tensors so edge indices stay aligned with split pieces), saves `self.dim` and `self.sizes = tuple(t.shape[dim] for t in tensors)`. `apply(grad)` splits `grad` by `self.sizes` along `self.dim` and returns the tuple of piece gradients.
- **`StackBackward(tensors, dim)`**: records `next_edges` and `input_metadata` for every tensor in `tensors` and saves `self.dim`. `apply(grad)` unbinds `grad` along `self.dim` and returns the tuple of slice gradients.
- **`SplitBackward(x, dim, piece_shapes)`**: records single edge `(_make_edge(x),)`, `input_metadata=(InputMetadata(x.shape, x.dtype, x.device),)`, and `num_inputs=len(piece_shapes)`. `apply(*grad_outputs)` replaces each `None` slot with `zeros(shape, dtype=self.dtype, device=self.device)` and returns `(cat(filled, dim=self.dim),)`.
- **`UnbindBackward(x, dim, piece_shapes)`**: records single edge `(_make_edge(x),)`, `input_metadata=(InputMetadata(x.shape, x.dtype, x.device),)`, and `num_inputs=len(piece_shapes)`. `apply(*grad_outputs)` replaces each `None` slot with `zeros(shape, dtype=self.dtype, device=self.device)` and returns `(stack(filled, dim=self.dim),)`.

## Verification

Check your implementation against these float64 targets (and run `gradcheck` on each):

| operation | inputs / loss | expected gradient(s) |
|---|---|---|
| `cat([a, b], dim=1)` | `a`: `(2, 2)`, `b`: `(2, 3)`, seed `[[1..5], [6..10]]` | `da = [[1, 2], [6, 7]]`, `db = [[3, 4, 5], [8, 9, 10]]` |
| `stack([s1, s2], dim=1)` | `s1, s2`: `(3,)`, seed `[[1, 10], [2, 20], [3, 30]]` | `ds1 = [1, 2, 3]`, `ds2 = [10, 20, 30]` |
| `x.split([2, 1, 2], dim=1)` | `x`: `(2, 5)`, `loss = (p0*2).sum() + (p0*3).sum() + (p2*7).sum()` | `dx = [[5, 5, 0, 7, 7], [5, 5, 0, 7, 7]]` |
| `u.unbind(dim=0)` | `u`: `(3, 3)`, `loss = (r0*1.5).sum() + (r2*-2).sum()` | `du = [[1.5, 1.5, 1.5], [0, 0, 0], [-2, -2, -2]]` |

## Constraints

- Forward outputs and gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and verified with `gradcheck` in float64.
- Calling `apply` on `CatBackward`, `StackBackward`, `SplitBackward`, and `UnbindBackward` with `_grad_enabled = True` and differentiable upstream gradients must return differentiable `Tensor` outputs (`requires_grad=True`, `grad_fn is not None`).
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Multi-head QKV projections (`q, k, v = qkv.split(..., dim=-1)`), gated activations like SwiGLU (`gate, up = h.chunk(2, dim=-1)`), and LSTM/GRU four-gate projections all rely on one multi-output split node whose outputs feed distinct branches of the computation graph. Meanwhile `cat` and `stack` reassemble per-head, per-step, or residual-stream tensors across layers and timesteps.
