After this lesson your engine supports functional differentiation via `nabla.grad(outputs, inputs, ...)`, computing gradients with respect to any combination of leaf and non-leaf tensors without mutating any `.grad` attribute, while pruning away every subgraph branch that cannot reach the requested inputs. This is the second lesson of the safety, `grad`, and higher-order group.

## What is already in your file

Your file already defines:

- `Engine.backward` and `Engine._run_ready_queue`, which already accept `inputs=None` and `accumulate_grad=True`, and `compute_dependencies(roots, needed=None)`, which already ignores any node outside `needed` when `needed is not None`.
- `InputBuffer`, `ReadyQueue`, `AccumulateGrad`, `_make_edge`, `ones_like`, `sum_to_size`, and `Node.release_variables`.
- Each `Tensor` stores `is_leaf`, `_grad_accumulator`, `grad_fn`, and `output_nr`.

Search the file for `# ---- nabla-grad-function ----`: your new stubs sit in two places (`_needed_nodes` right below `compute_dependencies`, and `grad` near the end of the file). You also replace the `# nabla-grad-function` stub lines inside `Engine._run_ready_queue` to wire target capture and subgraph pruning.

## Mental model

`Tensor.backward()` is a side-effecting full-graph pass: it visits every reachable node and accumulates gradients into every reachable leaf's `.grad`. `nabla.grad(outputs, inputs, ...)` differs in three ways:

1. **Pure functional return (`accumulate_grad=False`).** `grad` never reads or writes any tensor's `.grad` field. Instead, the engine records the gradient arriving at each requested input into a local `captured` dictionary keyed by input position, and `grad` returns a `tuple` matching `inputs`.
2. **Capturing both leaf and non-leaf inputs.** Every requested input `inp` corresponds to a `(node, slot)` pair in the backward graph: for a leaf tensor, `(inp._grad_accumulator, 0)` (note that if `inp` was never used in the graph, `_grad_accumulator` may still be `None`); for a non-leaf tensor, `(inp.grad_fn, inp.output_nr)`. Mapping `(node, slot) -> [idx, ...]` (a list of indices) handles duplicate entries in `inputs` and multi-output nodes like `SplitBackward` cleanly. When `node` pops from `ReadyQueue`, any non-`None` gradient in `slots[slot_idx]` is recorded into `captured[idx]` for each matching index.
3. **Subgraph pruning (`_needed_nodes`).** If a loss depends on `a` and `b` (`loss = f(a) + g(b)`) and the caller asks for `grad(loss, a)`, walking `g(b)` is wasted work and could even fail if `b`'s branch has freed or modified intermediates. `_needed_nodes(roots, target_nodes)` performs two iterative walks: first walk forward along `next_edges` from `roots` to collect all `reachable` nodes and build reverse `parents[child]` lists; second walk backward along `parents` starting from `target_nodes & reachable` to collect `needed`, the exact set of nodes lying on at least one path from `roots` to `target_nodes`. Passing `needed` into `compute_dependencies` and skipping edges outside `needed` prevents any unused branch from entering the ready queue. Furthermore, when a popped node has captured its target slot(s) and none of its outgoing `next_edges` enters `needed` (for example, a non-leaf input `y` when no upstream ancestor of `y` was requested), the engine skips calling `node.apply(*slots)` altogether.

> [!CHECK Suppose `a` and `b` are leaves, `y = Spy.apply(a) * 2.0`, `u = Spy.apply(b) * 5.0`, and `out = (y + u).sum()`. How many times does `Spy.backward` execute during `nb.grad(out, a)` versus during `nb.grad(out, y)`?]
> During `nb.grad(out, a)`, `target_nodes = {AccumulateGrad(a)}`, so `_needed_nodes` contains only the `a` branch (`SumBackward`, `AddBackward`, `MulBackward`, `Spy(a)`, `AccumulateGrad(a)`): `Spy(a)` runs once and `Spy(b)` runs `0` times. During `nb.grad(out, y)`, `target_nodes = {y.grad_fn}`, so `Spy(a)` is upstream of `y` and not in `needed`; after capturing `y`'s gradient, `y.grad_fn` has no outgoing edge in `needed` and skips `apply`, so `Spy.backward` runs `0` times on *both* branches.

## Specification

Write `_needed_nodes`, `grad`, and update `Engine._run_ready_queue`.

```python
def _needed_nodes(roots, target_nodes): ...

def grad(
    outputs,
    inputs,
    grad_outputs=None,
    retain_graph=None,
    create_graph=False,
    allow_unused=False,
): ...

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

### `_needed_nodes(roots, target_nodes)`

- `roots` is an iterable of `Node` objects (may contain `None`); `target_nodes` is an iterable/set of target `Node` objects.
- Uses **iterative** traversals only (no recursion, so deep chains never hit `RecursionError`).
- Returns the `set` of all `Node`s reachable from `roots` along `next_edges` from which at least one node in `target_nodes` is reachable along `next_edges` (including the reachable targets and roots themselves).
- Must keep the name `_needed_nodes` because `Engine._run_ready_queue` calls it.

### `Engine._run_ready_queue` (extension for `inputs`)

- When `inputs is not None`:
  - Builds `target_map` mapping `(node, slot) -> [idx, ...]` for every `inp` in `inputs` (`(inp._grad_accumulator, 0)` for leaves, `(inp.grad_fn, inp.output_nr)` for non-leaves, skipping `node is None`) and collects `target_nodes`.
  - Computes `needed = _needed_nodes(root_nodes, target_nodes)` and calls `compute_dependencies(root_nodes, needed=needed)`.
  - Ignores root edges and child edges whose target node is not in `needed`.
  - When a node pops from `ReadyQueue` (after any hook handling), records each non-`None` `slots[slot_idx]` into `captured[idx]` for every `idx` in `target_map[(node, slot_idx)]`.
  - If `needed is not None` and no edge in `node.next_edges` targets a node in `needed`, skips `node.apply(*slots)` (and does not release variables for that unexecuted node).
  - Returns `captured` (mapping input index to gradient `Tensor`) when `inputs is not None`, or `None` otherwise.

### `grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False)`

- Normalizes `outputs` and `inputs`: each may be a single `Tensor` or a sequence of `Tensor`s.
- Validates every output is a `Tensor` with `requires_grad=True` (else raises `RuntimeError`) and every input is a `Tensor` with `requires_grad=True` (else raises `RuntimeError`).
- Builds `seed_list` from `grad_outputs`:
  - If `grad_outputs is None`: every output must have `numel() == 1` (else raises `RuntimeError`); seeds with `ones_like(out)`.
  - Otherwise normalizes `grad_outputs` (single `Tensor` or sequence) and checks `len(g_tuple) == len(out_tuple)` (else raises `RuntimeError`). Any `None` entry requires a 1-element output and defaults to `ones_like(out)`; every non-`None` `Tensor` entry must satisfy `g.shape == out.shape` (else raises `RuntimeError`).
- Sets `retain_graph = bool(create_graph)` when `retain_graph is None`.
- Calls `Engine.backward(out_tuple, seed_list, retain_graph=retain_graph, create_graph=create_graph, inputs=in_tuple, accumulate_grad=False)`.
- Returns a `tuple` of length `len(in_tuple)` (always a tuple, even for a single `Tensor` input). For each index `idx`, uses `captured[idx]` if present; otherwise appends `None` if `allow_unused` is true, or raises `RuntimeError` mentioning `"allow_unused"` if `allow_unused` is false.

## Example (faded)

Trace `x = [2.0, 3.0]`, `w = [5.0, 6.0]` (both `requires_grad=True`), `y = x * 2.0`, `z = (y ** 2 + w * 3.0).sum()` in float64:

1. **Non-leaf target with pruning:** `nb.grad(z, y, retain_graph=True)` sets `target_nodes = {y.grad_fn}`. `_needed_nodes` drops the entire `w * 3.0` branch and `AccumulateGrad(x)`. The engine returns `([8.0, 12.0],)` (a 1-tuple) while `x.grad` and `w.grad` remain `None`.
2. **Mixed leaf + non-leaf targets (your turn):** For `nb.grad(z, (x, y), retain_graph=True)` and then `nb.grad(z, (x, unused), allow_unused=True)`:
   - Which nodes belong to `_needed_nodes` for `(x, y)` (and why must `y.grad_fn` now execute `apply` after capturing `gy`)?
   - Confirm you obtain `gx = [16.0, 24.0]`, `gy = [8.0, 12.0]`, `x.grad is None`, and `(gx, None)` when `unused` is an unrelated leaf with `allow_unused=True`.

## Constraints

- Gradients and error types are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`).
- `grad` must never modify `.grad` on any leaf or non-leaf tensor (leaving `None` as `None` and leaving any pre-existing `.grad` untouched).
- Unused branches and nodes strictly upstream of requested non-leaf inputs must never have their `apply` / `backward` executed.
- `_needed_nodes` must be iterative and handle 2,000-node chains without `RecursionError`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

Functional differentiation (`torch.autograd.grad`) is the backbone of higher-order gradients (gradient penalties in WGAN-GP, MAML meta-learning, physics-informed neural networks, and Hessian-vector products), where you need gradients as first-class tensors without clobbering `.grad` buffers. Subgraph pruning guarantees you only pay for the exact slice of the graph between your outputs and requested inputs.
