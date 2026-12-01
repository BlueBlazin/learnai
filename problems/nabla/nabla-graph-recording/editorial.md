## The idea

Reverse-mode automatic differentiation records a directed acyclic graph (DAG) of backward operations during the forward pass. The key architectural invariant, borrowed directly from PyTorch, is that **tensors are values, while `Node` objects are the vertices of the backward graph**.

Each `Node` stores:

- `next_edges`: a tuple of `Edge(function, input_nr)` entries, one per forward input. An input that does not require gradients gets `Edge(None, 0)`, keeping positional indices aligned with `input_metadata` and with the gradients `apply` will return.
- `input_metadata`: a tuple of `InputMetadata(shape, dtype, device)` entries so the engine can later un-broadcast gradients centrally without every node re-deriving input shapes.
- `sequence_nr`: a monotonically increasing creation timestamp that the ready-queue scheduler uses later to prefer recently created nodes.

Leaf tensors never have a `grad_fn`. Instead, `_make_edge` lazily allocates a single `AccumulateGrad(t)` sink per leaf, caches it on `t._grad_accumulator`, and points every edge for that leaf to `(t._grad_accumulator, 0)`. When the same leaf appears in multiple operations, all paths converge on that single sink node.

## Reference solution (Python)

```python
class Node:
    def __init__(self, next_edges=(), input_metadata=(), num_inputs=1):
        self.next_edges = tuple(next_edges)
        self.input_metadata = tuple(input_metadata)
        self.num_inputs = num_inputs
        self.sequence_nr = _next_sequence_nr()
        self._saved = ()
        self._freed = False
        self._hooks = {}

    def save_for_backward(self, *tensors):
        saved = []
        for t in tensors:
            if isinstance(t, Tensor):
                saved.append((t, t.data._version))
            else:
                saved.append((t, None))
        self._saved = tuple(saved)

    @property
    def saved_tensors(self):
        return tuple(t for t, _ in self._saved)

    def apply(self, *grad_outputs):
        raise NotImplementedError


class AccumulateGrad(Node):
    def __init__(self, variable):
        super().__init__(next_edges=(), input_metadata=(), num_inputs=1)
        self.variable = variable


def _make_edge(t):
    if not isinstance(t, Tensor) or not t.requires_grad:
        return Edge(None, 0)
    if t.is_leaf:
        if t._grad_accumulator is None:
            t._grad_accumulator = AccumulateGrad(t)
        return Edge(t._grad_accumulator, 0)
    return Edge(t.grad_fn, t.output_nr)
```

```python
class Tensor:
    def __init__(self, data, requires_grad=False, grad_fn=None, output_nr=0):
        if not isinstance(data, dd.Tensor):
            raise TypeError(f"Tensor data must be a dyad.Tensor, got {type(data).__name__}")
        if grad_fn is not None:
            requires_grad = True
        if requires_grad and not data.dtype.is_floating_point:
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        self.data = data
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self.grad_fn = grad_fn
        self.output_nr = output_nr
        self._grad_accumulator = None
        self._retains_grad = False

    @property
    def is_leaf(self):
        return not self.requires_grad or self.grad_fn is None

    def __add__(self, other):
        other = _ensure_tensor(other, self)
        out_data = self.data + other.data
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            node = AddBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)

    def __mul__(self, other):
        other = _ensure_tensor(other, self)
        out_data = self.data * other.data
        if _grad_enabled and (self.requires_grad or other.requires_grad):
            node = MulBackward(self, other)
            return Tensor(out_data, requires_grad=True, grad_fn=node)
        return Tensor(out_data, requires_grad=False)
```

```python
class AddBackward(Node):
    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )


class MulBackward(Node):
    def __init__(self, a, b):
        super().__init__(
            next_edges=(_make_edge(a), _make_edge(b)),
            input_metadata=(
                InputMetadata(a.shape, a.dtype, a.device),
                InputMetadata(b.shape, b.dtype, b.device),
            ),
        )
        self.save_for_backward(a, b)
```

Notice that `Tensor.__init__` checks `grad_fn is not None` before checking `is_floating_point`, so passing a `grad_fn` always implies `requires_grad=True` and still enforces the floating-point invariant. In `Node.save_for_backward`, storing `(t, t.data._version)` prepares for version-counter validation later; storing `(t, ...)` or plain tensors both satisfy this lesson's contract.

## Common mistakes

- **Marking non-grad tensors as non-leaf** (`is_leaf_false_for_no_grad`): writing `self.grad_fn is None and self.requires_grad` returns `False` for ordinary `requires_grad=False` tensors, violating PyTorch's rule that every tensor with `requires_grad=False` is a leaf.
- **Creating a fresh `AccumulateGrad` on every edge** (`fresh_accumulate_grad`): if `_make_edge` does not cache on `t._grad_accumulator`, two branches referencing leaf `x` point to two distinct `AccumulateGrad` nodes, breaking DAG fan-out merging and dependency counting.
- **Requiring all inputs to have `requires_grad=True`** (`requires_grad_all_inputs`): using `and` instead of `or` silently drops the graph whenever a differentiable tensor is added to or multiplied by a constant, a scalar, or a frozen parameter.
- **Recording a node when no input requires gradients** (`records_when_no_grad_needed`): attaching an `AddBackward` node when neither operand requires grad turns inference-only outputs into non-leaf tensors and wastes memory.
- **Allowing `requires_grad=True` on integer or boolean tensors** (`allows_int_requires_grad`): gradients are continuous derivatives; PyTorch raises `RuntimeError` immediately at construction time rather than failing deep in `backward()`.
- **Saving `MulBackward` operands in the wrong order** (`mul_swaps_saved_tensors`): saving `(b, a)` instead of `(a, b)` causes `MulBackward.apply` in the next lesson to swap the gradients of `a` and `b`.
- **Filtering out `Edge(None, 0)` from `next_edges`** (`drops_none_edge`): omitting `None` edges shifts operand indices so `next_edges[i]` no longer corresponds to `input_metadata[i]` or to the `i`-th gradient returned by `apply`.
- **Ignoring `_grad_enabled`** (`ignores_grad_enabled`): recording nodes even when `_grad_enabled` is `False` breaks `no_grad` and causes `Engine` backward passes to build unwanted graphs over gradient ops.
- **Importing a forbidden library** (`uses_torch`): violates the module constraint against NumPy, PyTorch, and other autodiff libraries.

## Complexity

Recording one binary operation does $O(1)$ graph work on top of the underlying `dyad` arithmetic: constructing one `Node`, two `Edge` tuples, two `InputMetadata` tuples, and at most two `AccumulateGrad` allocations (amortized $O(1)$ per leaf).

## In the wild

PyTorch's backward node base class is `torch::autograd::Node` in `torch/csrc/autograd/node.h`, and edge collection happens through `collect_next_edges` and `compute_requires_grad` in `torch/csrc/autograd/VariableTypeUtils.h`.

- **The same.** Every PyTorch `Node` stores `next_edges_` as a list of `Edge(function, input_nr)`, assigns a monotonically increasing `sequence_nr_`, and connects leaves to a lazily cached `AccumulateGrad` sink (`grad_accumulator`) rather than storing a `grad_fn` on the leaf itself. Operations inspect `compute_requires_grad(self, other)` (which checks grad mode and whether any input requires gradients) before allocating a `Node` and calling `collect_next_edges`.
- **Different.** In PyTorch's C++ runtime, `AutogradMeta` holds `grad_accumulator_` as a `std::weak_ptr<Node>` so the sink does not create a reference cycle keeping unused graphs alive, and `SavedVariable` wraps each saved tensor with hooks and version metadata in C++. `nabla` stores a direct Python reference on `_grad_accumulator` and plain tuples in `_saved`, which keeps the core graph mechanics readable in pure Python while preserving the exact DAG topology you can inspect with `y.grad_fn.next_functions` in PyTorch 2.15.
