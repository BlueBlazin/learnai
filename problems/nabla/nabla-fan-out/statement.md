After this lesson your engine differentiates arbitrary directed acyclic graphs (DAGs) with shared tensors and fan-out, visiting every node once in reverse topological order and summing incoming gradients before calling `node.apply`. This is the final lesson of the engine core group.

## What is already in your file

Your file already defines `Node`, `AccumulateGrad`, `_make_edge`, `Tensor` (with `__add__`, `__mul__`, `backward`), `AddBackward`, `MulBackward`, and `Engine` (`backward` and `_run_chain`).

Search the file for `# ---- nabla-fan-out ----`: your new stubs sit under it in two places (`topo_sort` and `Engine._run_topo`). Also update `Engine.backward` (under `# ---- nabla-first-backward ----`) to call `Engine._run_topo(roots, grad_outputs)`.

## Mental model

In a general computation graph, one tensor often feeds multiple downstream operations (fan-out): `y = x * x`, residual connections `y = h + f(h)`, or shared weights across time steps. The graph is a DAG, not a tree.

The plain stack walk of `_run_chain` breaks on fan-out in two ways:

1. **Exponential blowup.** In a chain of $k$ diamonds (`h = (h + c1) * (h + c2)` repeated $k$ times), a stack walk that does not merge gradients visits the earliest node $2^k$ times instead of once.
2. **Premature execution.** A node must run **once**, only **after** every downstream consumer has delivered and summed its gradient contribution into the node's input slots.

Two pieces solve both problems together:

- **Reverse topological order (`topo_sort`).** Traverse reachable nodes from `roots` using an **iterative** post-order depth-first search (so deep graphs never hit Python's recursion limit), then reverse the post-order list. In the reversed list, every consumer node appears strictly before every node in its `next_edges`.
- **Per-node slot buffers (`Engine._run_topo`).** Allocate a list of `node.num_inputs` gradient slots (initially `None`) for every node in `order`. Seed the slots for `(roots, grad_outputs)` by adding into `(edge.function, edge.input_nr)`. Then walk `order` from front to back: by the time the loop reaches `node`, every consumer has already run and added its gradient into `buffers[node]`, so `node.apply(*slots)` executes exactly once with the complete summed gradients.

![Diamond DAG backward pass for out = u * v + u where u = 2a and v = 3a, summing gradients before each node runs once.](assets/diamond-fan-out.svg)

> [!CHECK In a chain of 20 diamonds `h = (h + 0.5) * (h + k)` built from one leaf `x`, how many times does `Engine._run_topo` invoke the first `MulBackward.apply`, compared with `Engine._run_chain`?]
> `Engine._run_topo` invokes it **once**, after both downstream branches have summed into its buffer. `Engine._run_chain` pushes it onto the stack along every path from the output, invoking it $2^{19} = 524{,}288$ times.

## Specification

Write `topo_sort`, `Engine._run_topo`, and update `Engine.backward`.

### `topo_sort`

```python
def topo_sort(roots): ...
```

- `roots` is an iterable of `Node` objects (which may include `None` entries or duplicates).
- Returns a `list` of every unique `Node` reachable by following `node.next_edges` (skipping edges with `edge.function is None`), in **reverse topological order**: for every node `u` in the list and every non-`None` `edge.function` `v` in `u.next_edges`, `u` appears strictly before `v`.
- Must be **iterative** (using an explicit Python stack, not recursion) so graphs deeper than Python's recursion limit (1,500+ nodes) succeed without `RecursionError`.

### `Engine._run_topo` and `Engine.backward`

```python
class Engine:
    @staticmethod
    def backward(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ): ...

    @staticmethod
    def _run_topo(roots, grad_outputs): ...
```

- **`Engine.backward`** dispatches to `Engine._run_topo(roots, grad_outputs)`.
- **`Engine._run_topo(roots, grad_outputs)`**:
  - Temporarily disables module-level `_grad_enabled` for the backward walk and restores the previous value in a `finally` block.
  - Maps each root tensor through `_make_edge` to obtain its target node and input slot, collects all non-`None` root nodes, and computes a reverse topological order with `topo_sort`.
  - Maintains a per-node list of `node.num_inputs` gradient slots (initially `None`) for every node in the topological order.
  - Seeds root gradients: for each `(root, grad)` pair whose root edge has a non-`None` `function` and `grad is not None`, accumulates `grad` into that node's `edge.input_nr` slot (storing it if empty, or adding to the existing tensor otherwise).
  - Visits each node in reverse topological order:
    - If every slot for the node is `None`, skips the node without calling `apply`.
    - Otherwise invokes `node.apply(*slots)` with its accumulated input gradients.
    - Pairs each returned input gradient with its matching entry in `node.next_edges` (skipping any entry where `edge.function is None` or the gradient is `None`):
      - If a matching `node.input_metadata[i]` entry exists and the gradient's shape differs from `node.input_metadata[i].shape`, raises `NotImplementedError` (the arithmetic and un-broadcasting lesson replaces this with `sum_to_size`).
      - Accumulates the gradient into `edge.function`'s slot `edge.input_nr` (storing it if empty, or adding to the existing tensor otherwise).

## Example (faded)

Consider two fan-out graphs:

1. **Self-multiplication.** `y = x * x` at `x = 3.0`: `MulBackward` has `next_edges = (Edge(acc_x, 0), Edge(acc_x, 0))` targeting the same `AccumulateGrad(x)`. `MulBackward.apply(1.0)` returns `(3.0, 3.0)`. Both edges accumulate into `acc_x`'s slot `0`, yielding `3.0 + 3.0 = 6.0` before `acc_x.apply(6.0)` runs once.
2. **Diamond (your turn).** Using the same graph shape as the diagram above (`u = a * 2.0`, `v = a * 3.0`, `out = u * v + u`), trace the buffer values at `a = 3.0` (`u = 6.0`, `v = 9.0`, `out = 60.0`) in reverse topological order and verify what summed gradients arrive at `MulBackward(u)` and `AccumulateGrad(a)` (you should obtain `10.0` and `38.0`).

## Constraints

- Gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`).
- Any valid reverse topological order is accepted for `topo_sort`; tests check reachability, uniqueness, and the edge-ordering invariant rather than one fixed tie-breaking order.
- Do not call `.backward()` twice on the same graph unless `retain_graph=True`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Every real neural network is a DAG with heavy fan-out: residual skip connections in transformers, weight sharing across every token in a sequence, and recurrent hidden states that feed both the loss and the next time step. Topological merging guarantees that backward runtime is linear in the number of forward operations ($O(V + E)$) instead of exponential in depth.
