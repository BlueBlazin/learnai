After this lesson your library can wrap `dyad` tensors in differentiable `nabla.Tensor` objects and record the dynamic backward computation graph for addition and multiplication. This is the first lesson of the engine core group and the foundation every later operation builds on.

## How the course works

The file in the editor is your whole `nabla` library, and each lesson adds new definitions to it. The next lesson opens on the file accepted here with empty stubs for its new pieces, and every submit reruns all earlier lessons as regression checks. A complete `dyad` library is provided automatically (`import dyad as dd`). The module's primer has the full map.

## What is already in your file

The starter provides finished helpers and factories above and around your stubs. Read now:

- **`Edge = namedtuple("Edge", ["function", "input_nr"])`**: a directed link in the backward graph pointing to a `Node` (`function`, or `None` when an input needs no gradient) and the gradient slot (`input_nr`) it feeds.
- **`InputMetadata = namedtuple("InputMetadata", ["shape", "dtype", "device"])`**: records the shape, dtype, and device of each forward input on its backward node.
- **`_grad_enabled`** (boolean, initially `True`) and **`_next_sequence_nr()`**: global gradient-recording switch and monotonically increasing integer counter for node creation order.
- **`_ensure_tensor(value, ref)`**: converts a `Tensor`, a `dd.Tensor`, or a Python `bool`/`int`/`float` into a `Tensor` (non-differentiable when newly wrapped, matching `ref.dtype` and `ref.device` for Python scalars), or raises `TypeError`.
- **`_format_nabla_tensor(t)`**, **`Tensor` metadata forwarders** (`shape`, `dtype`, `ndim`, `device`, `numel`, `size`, `stride`, `item`, `tolist`, `__len__`, `__repr__`, `__hash__`, `__radd__`, `__rmul__`), and **factories** (`tensor`, `zeros`, `ones`, `full`, `zeros_like`, `ones_like`).

Search the file for `# ---- nabla-graph-recording ----`: your stubs sit under it in three places (`Node`/`AccumulateGrad`/`_make_edge`, `Tensor`, and `AddBackward`/`MulBackward`).

## Mental model

PyTorch's autograd separates **tensors** from **backward graph nodes**.

- A **`Tensor`** holds a `dyad.Tensor` in `.data`, a flag `.requires_grad`, a slot `.grad` (initially `None`), a reference `.grad_fn` to the `Node` that produced it, and `.output_nr` (which output of that node it is, `0` for single-output ops).
- A **`Node`** represents one backward operation. Its `next_edges` tuple holds one `Edge(function, input_nr)` per forward input, in operand order. Its `input_metadata` tuple holds the matching `InputMetadata` for each forward input.
- A **leaf tensor** is any tensor not produced by a recorded operation (`not requires_grad or grad_fn is None`). Leaves never store a `grad_fn`. When an operation consumes a leaf with `requires_grad=True`, the graph connects to an **`AccumulateGrad`** sink node bound to that leaf. Each leaf caches its own `AccumulateGrad` in `_grad_accumulator`, so every operation using the same leaf points to the exact same sink object.

![Backward graph recorded for y = (x * w) + b, showing Tensor, Node, Edge, and AccumulateGrad sinks.](assets/graph-recording.svg)

> [!CHECK If `x` is a user-created leaf with `requires_grad=True`, and you compute `p = x * w` and `y = p + x`, what is `x.grad_fn`, and how many `AccumulateGrad` instances exist for `x`?]
> `x.grad_fn` is `None`, because `x` is a leaf tensor. Exactly one `AccumulateGrad` instance exists for `x`: `_make_edge(x)` creates it once, caches it on `x._grad_accumulator`, and returns `Edge(x._grad_accumulator, 0)` for both `MulBackward` and `AddBackward`.

## Specification

Write the bodies of the stubs in the starter. Backward `apply` methods are implemented in the next lesson; this lesson tests forward values and graph recording only.

### `Node`, `AccumulateGrad`, and `_make_edge`

```python
class Node:
    def __init__(self, next_edges=(), input_metadata=(), num_inputs=1): ...
    def save_for_backward(self, *tensors): ...
    @property
    def saved_tensors(self): ...
    def apply(self, *grad_outputs): ...

class AccumulateGrad(Node):
    def __init__(self, variable): ...

def _make_edge(t): ...
```

- **`Node.__init__`** stores `self.next_edges = tuple(next_edges)`, `self.input_metadata = tuple(input_metadata)`, `self.num_inputs = num_inputs`, `self.sequence_nr = _next_sequence_nr()`, `self._saved = ()`, `self._freed = False`, and `self._hooks = {}` (the last two attributes are initialized here for later lessons).
- **`Node.save_for_backward(*tensors)`** saves the given tensors (or `None` placeholders) on the node so `saved_tensors` returns them in the same order as a tuple. (Graph release and storage-version checks arrive in later lessons.)
- **`Node.apply(*grad_outputs)`** leaves `raise NotImplementedError` as the abstract base method.
- **`AccumulateGrad.__init__(variable)`** initializes a `Node` with `next_edges=()`, `input_metadata=()`, `num_inputs=1`, and stores `self.variable = variable`.
- **`_make_edge(t)`** (kept by name across lessons):
  - If `t` is not a `Tensor` or `not t.requires_grad`, return `Edge(None, 0)`.
  - If `t.is_leaf`, lazily create `AccumulateGrad(t)` in `t._grad_accumulator` when it is `None`, and return `Edge(t._grad_accumulator, 0)`.
  - Otherwise (non-leaf), return `Edge(t.grad_fn, t.output_nr)`.

### `Tensor`

```python
class Tensor:
    def __init__(self, data, requires_grad=False, grad_fn=None, output_nr=0): ...
    @property
    def is_leaf(self): ...
    def __add__(self, other): ...
    def __mul__(self, other): ...
```

- **`Tensor.__init__`**:
  - Raises `TypeError` if `data` is not a `dd.Tensor`.
  - If `grad_fn is not None`, forces `requires_grad = True`.
  - If `requires_grad` is true and `not data.dtype.is_floating_point`, raises `RuntimeError` (only floating-point tensors can require gradients).
  - Sets `self.data = data`, `self.requires_grad = bool(requires_grad)`, `self.grad = None`, `self.grad_fn = grad_fn`, `self.output_nr = output_nr`, `self._grad_accumulator = None`, and `self._retains_grad = False`.
- **`Tensor.is_leaf`**: returns `True` when `not self.requires_grad or self.grad_fn is None`, and `False` otherwise.
- **`Tensor.__add__(other)`** and **`Tensor.__mul__(other)`**:
  - Convert `other = _ensure_tensor(other, self)`.
  - Compute `out_data = self.data + other.data` (or `self.data * other.data`).
  - If `_grad_enabled` is true and `(self.requires_grad or other.requires_grad)`, create `AddBackward(self, other)` (or `MulBackward(self, other)`) and return `Tensor(out_data, requires_grad=True, grad_fn=node)`.
  - Otherwise return `Tensor(out_data, requires_grad=False)` with `grad_fn=None`.

### `AddBackward` and `MulBackward`

```python
class AddBackward(Node):
    def __init__(self, a, b): ...

class MulBackward(Node):
    def __init__(self, a, b): ...
```

- Both record `next_edges=(_make_edge(a), _make_edge(b))` and `input_metadata=(InputMetadata(a.shape, a.dtype, a.device), InputMetadata(b.shape, b.dtype, b.device))` with `num_inputs=1`.
- `MulBackward.__init__` also calls `self.save_for_backward(a, b)` in operand order `(a, b)` so the backward pass can multiply the upstream gradient by the other operand. `AddBackward` saves no tensors.

## Example

Compute `p = x * w` and `y = p + b` with `x = [2.0, -1.0]` (`requires_grad=True`), `w = [3.0, 4.0]` (`requires_grad=True`), and `b = [0.5, -0.5]` (`requires_grad=False`):

1. **Create leaves.** `x`, `w`, and `b` all have `grad_fn=None` and `is_leaf=True`. `x` and `w` have `requires_grad=True`; `b` has `requires_grad=False`.
2. **Record `p = x * w`.** `out_data` is `[6.0, -4.0]`. Because `x` or `w` requires grad and `_grad_enabled` is `True`, `MulBackward(x, w)` is created:
   - `_make_edge(x)` allocates `acc_x = AccumulateGrad(x)`, caches it on `x._grad_accumulator`, and returns `Edge(acc_x, 0)`.
   - `_make_edge(w)` allocates `acc_w = AccumulateGrad(w)` and returns `Edge(acc_w, 0)`.
   - `p.grad_fn.next_edges` is `(Edge(acc_x, 0), Edge(acc_w, 0))`, `p.grad_fn.saved_tensors` is `(x, w)`, `p.is_leaf` is `False`, and `p.output_nr` is `0`.
3. **Record `y = p + b`.** `out_data` is `[6.5, -4.5]`. Because `p` requires grad, `AddBackward(p, b)` is created:
   - `_make_edge(p)` returns `Edge(p.grad_fn, 0)` because `p` is non-leaf.
   - `_make_edge(b)` returns `Edge(None, 0)` because `b.requires_grad` is `False`.
   - `y.grad_fn.next_edges` is `(Edge(p.grad_fn, 0), Edge(None, 0))`, and `y.grad_fn.sequence_nr > p.grad_fn.sequence_nr`.
4. **Reuse a leaf.** Computing `z = y + x` gives `z.grad_fn.next_edges[1].function is acc_x`: the same `AccumulateGrad` sink is reused.

In PyTorch 2.15, `(xt * wt + bt).grad_fn.next_functions` produces the exact same topology: `((MulBackward0, 0), (None, 0))`, and `(xt * wt).grad_fn.next_functions` is `((AccumulateGrad, 0), (AccumulateGrad, 0))`.

## Constraints

- Forward numerical results are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`); graph structure, types, object identity of cached sinks, and exception types are compared exactly.
- Keep the fixed attribute names listed in the specification (`data`, `requires_grad`, `grad`, `grad_fn`, `output_nr`, `is_leaf`, `_grad_accumulator`, `_retains_grad`, `next_edges`, `input_metadata`, `num_inputs`, `sequence_nr`, `_saved`, `_freed`, `_hooks`, `variable`) and `_make_edge`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every reverse-mode framework built for dynamic models (PyTorch, micrograd, needle) must construct a graph as forward code runs, without knowing the control flow ahead of time. Separating `Tensor` from `Node` lets a tensor participate in forward arithmetic and leave scope while its backward `Node` remains alive only as long as the backward pass needs it, and caching one `AccumulateGrad` sink per leaf guarantees that all paths to a shared parameter merge into a single node before updating `.grad`.
