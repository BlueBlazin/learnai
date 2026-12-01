After this lesson your engine replaces static topological sorting with PyTorch's real backward scheduler: iterative dependency counting, per-node `InputBuffer` slot accumulation, and a newest-first `ReadyQueue` max-heap that handles 10,000-node chains with zero recursion. This is the first lesson of the engine and lifetime group.

## What is already in your file

Your file already holds the complete `nabla` library through `nabla-rnn-backward`. This lesson relies on:

- `Node` (with `next_edges`, `input_metadata`, `num_inputs`, `sequence_nr`, `_hooks`), `Edge(function, input_nr)`, `AccumulateGrad`, `_make_edge`, `_grad_enabled`, and `sum_to_size`.
- `Engine` (with `backward`, `_run_chain`, and `_run_topo`).

Search the file for `# ---- nabla-ready-queue ----`: your new stubs sit in two places (`InputBuffer`, `ReadyQueue`, and `compute_dependencies` at module level, and `Engine._run_ready_queue` inside `Engine`). Also update `Engine.backward` (under `# ---- nabla-first-backward ----`) to dispatch to `Engine._run_ready_queue`.

## Mental model

In `Engine._run_topo`, the engine precomputes one fixed topological list before any gradient flows. PyTorch's C++ engine instead uses dynamic Kahn's scheduling driven by three small structures:

1. **Incoming edge counts (`compute_dependencies`).** Walk the reachable backward subgraph iteratively from `roots` and count, for every reachable `Node`, how many edges from other reachable nodes point into it. A root with no incoming edges from within the subgraph has count `0`; a node consumed by two branches of a diamond has count `2`.
2. **Per-node gradient accumulation (`InputBuffer`).** While a node's remaining dependency count is above `0`, it sits in a waiting map paired with an `InputBuffer` of `node.num_inputs` slots. Each finished consumer adds its output gradient into `edge.input_nr` (summing on fan-out) and decrements `deps[child]` by `1`.
3. **Newest-first priority scheduling (`ReadyQueue`).** Whenever a node's dependency count reaches `0`, it moves into `ReadyQueue`, a max-priority queue ordered by `node.sequence_nr` (highest first). Running the most recently created ready node first mirrors LIFO stack locality, freeing short-lived activations sooner once graph-lifetime release is added in the next lesson. Because `sequence_nr` only orders *already-ready* nodes (and is not guaranteed monotonic across threads or multi-root graphs where one root feeds another), `deps[node] == 0` is strictly required before pushing a node.

![Dynamic Kahn's backward loop: compute_dependencies counts incoming edges, not_ready accumulates gradients per slot until deps reaches zero, and ReadyQueue pops highest sequence_nr first.](assets/ready-queue-loop.svg)

![Step the backward pass on a fan-out diamond graph. Watch dependency counts drop, InputBuffer sum both branches, and ReadyQueue pop highest sequence_nr first.](interactive:ready-queue-backward)

> [!CHECK In a diamond where `u = a * 2`, `v = a * 3`, and `z = u + v`, `Mul(u)` and `Mul(v)` both point to `AccumulateGrad(a)`. What happens if `compute_dependencies` visits `Mul(u)`'s outgoing edges twice when traversing from two downstream paths, and which of `Mul(u)` or `Mul(v)` should `ReadyQueue` pop first once both are ready?]
> Visiting a node's outgoing edges more than once over-counts `deps[AccumulateGrad(a)]`, so its count never reaches `0` and `AccumulateGrad(a)` is silently skipped (a deadlock). Once both `Mul(u)` and `Mul(v)` have `deps == 0`, `ReadyQueue` pops `Mul(v)` first because `v` was created after `u` (`v.grad_fn.sequence_nr > u.grad_fn.sequence_nr`).

## Specification

Write `InputBuffer`, `ReadyQueue`, `compute_dependencies`, `Engine._run_ready_queue`, and update `Engine.backward`.

```python
class InputBuffer:
    def __init__(self, num_inputs): ...
    def add(self, slot, grad): ...
    def to_tuple(self): ...

class ReadyQueue:
    def __init__(self): ...
    def push(self, node): ...
    def pop(self): ...
    def __bool__(self): ...
    def __len__(self): ...

def compute_dependencies(roots, needed=None): ...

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
    def _run_ready_queue(
        roots,
        grad_outputs,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        accumulate_grad=True,
    ): ...
```

### `InputBuffer`

- Stores `self.slots`, a list of length `num_inputs` initialized to `None`.
- `add(slot, grad)` ignores `grad is None`; otherwise stores `grad` in `self.slots[slot]` if that slot is `None`, or sums `self.slots[slot] + grad` if a gradient is already present.
- `to_tuple()` returns `tuple(self.slots)`.

### `ReadyQueue`

- Max-priority queue over `Node` objects ordered by `node.sequence_nr` (highest pops first).
- `push(node)` inserts `node` without ever comparing `Node` objects directly (so ties in `sequence_nr` never raise `TypeError`).
- `pop()` removes and returns the queued `Node` with the highest `sequence_nr`.
- `__bool__()` and `__len__()` reflect whether the queue is non-empty and its current size.

### `compute_dependencies(roots, needed=None)`

- `roots` is an iterable of `Node` objects (may contain `None` or duplicate entries). When `needed` is not `None`, ignore any node not in `needed`.
- Performs an **iterative** graph walk (explicit stack or queue, no recursion) so a 10,000-node chain never raises `RecursionError`.
- Expands each reachable node's `next_edges` **at most once**, incrementing `deps[child]` by `1` for every non-`None` edge target (within `needed` when specified). Note that two distinct edges from the same node to the same child (such as `x * x`) increment `deps[child]` twice.
- Returns `deps`, a `dict` mapping every reachable `Node` to its incoming edge count (roots with no incoming edges from within the subgraph map to `0`).

### `Engine.backward` and `Engine._run_ready_queue`

- `Engine.backward` dispatches to `Engine._run_ready_queue` forwarding all six arguments (`roots`, `grad_outputs`, `retain_graph`, `create_graph`, `inputs`, `accumulate_grad`).
- `Engine._run_ready_queue`:
  - Sets module-level `_grad_enabled = bool(create_graph)` for the backward pass and always restores the previous value in a `finally` block (even if a node raises).
  - If `inputs is not None`, raises `NotImplementedError` (implemented in `nabla-grad-function`). Each node also carries `node._hooks`, a `dict` mapping `slot_idx` to a list of hook handles; if a popped node has a non-empty hook list for a populated slot (`slots[slot_idx] is not None`), raises `NotImplementedError` (implemented in `nabla-hooks`).
  - Maps `roots` via `_make_edge`, collects non-`None` root nodes, and calls `compute_dependencies(root_nodes)`.
  - Seeds each root's `InputBuffer` via `add(edge.input_nr, g)` (skipping `None` nodes or `None` grads), and pushes every root node whose `deps[node] == 0` and that received a buffer into `ReadyQueue`.
  - While `ReadyQueue` is non-empty:
    - Pops the highest-`sequence_nr` node and retrieves its buffered slots.
    - If every slot is `None`, skips calling `node.apply`, but **still propagates zero-dependency completion** across `node.next_edges`: for each `edge` with `edge.function is not None`, decrements `deps[edge.function]` by `1`, and once `deps[edge.function] == 0`, ensures `edge.function` has an `InputBuffer` and pushes it onto `ReadyQueue` (preventing deadlocks when one diamond branch sends `None` through an intermediate node while another branch supplies a real gradient).
    - If the node is an `AccumulateGrad`, calls `node.apply(slots[0])` only when `accumulate_grad` is true, then continues.
    - Otherwise calls `grads_out = node.apply(*slots)`.
    - For each `(i, edge)` in `enumerate(node.next_edges)` with `edge.function is not None`:
      - Takes `g_in = grads_out[i]` if `i < len(grads_out)` else `None`.
      - When `g_in is not None`: un-broadcasts `g_in` with `sum_to_size(g_in, expected)` whenever `i < len(node.input_metadata)` and `g_in.shape != node.input_metadata[i].shape`, then adds `g_in` into `edge.function`'s `InputBuffer` at `edge.input_nr`.
      - Decrements `deps[edge.function]` by `1`. Once `deps[edge.function] == 0`, pushes `edge.function` onto `ReadyQueue` (even if `g_in` was `None`, so zero-dependency completion propagates cleanly).

## Example

Trace `a = 2.0`, `u = a * 2.0` (`4.0`), `w = u + 1.0` (`5.0`), `v = a * 3.0` (`6.0`), `out = w * v + u` (`34.0`), starting from `sequence_nr = 0`:

1. **Forward nodes and `compute_dependencies`:**
   - `acc_a` (`seq=0`, `deps=2`), `Mul(u)` (`seq=1`, `deps=2`), `Add(w)` (`seq=2`, `deps=1`), `Mul(v)` (`seq=3`, `deps=1`), `Mul(wv)` (`seq=4`, `deps=1`), `Add(out)` (`seq=5`, `deps=0`).
2. **Schedule execution (step by step):**
   - **Step 1:** Pop `Add(out)` (`seq=5`) with `[1.0]`. Delivers `1.0` to `Mul(wv)` (`deps: 1 -> 0`, pushed to `ReadyQueue`) and `1.0` to `Mul(u)` (`deps: 2 -> 1`, stays in `not_ready`).
   - **Step 2:** Pop `Mul(wv)` (`seq=4`) with `[1.0]`. Delivers `v = 6.0` to `Add(w)` (`seq=2`, `deps: 1 -> 0`, pushed) and `w = 5.0` to `Mul(v)` (`seq=3`, `deps: 1 -> 0`, pushed).
   - **Step 3:** Both `Mul(v)` (`seq=3`) and `Add(w)` (`seq=2`) are ready. `ReadyQueue` pops `Mul(v)` first (`3 > 2`) with `[5.0]`, delivering `15.0` to `acc_a` (`deps: 2 -> 1`).
   - **Step 4:** Pop `Add(w)` (`seq=2`) with `[6.0]`, delivering `6.0` to `Mul(u)` (`InputBuffer` sums `1.0 + 6.0 = 7.0`, `deps: 1 -> 0`, pushed).
   - **Step 5:** Pop `Mul(u)` (`seq=1`) with `[7.0]`, delivering `14.0` to `acc_a` (`InputBuffer` sums `15.0 + 14.0 = 29.0`, `deps: 1 -> 0`, pushed).
   - **Step 6:** Pop `acc_a` (`seq=0`) with `[29.0]`, storing `a.grad = 29.0` (matching $d(6a^2 + 5a)/da = 12(2) + 5 = 29$).

## Constraints

- Gradients are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`).
- A 10,000-node scalar chain must complete without `RecursionError`.
- Execution order must pop the ready node with the highest `sequence_nr` first, regardless of operand order in `next_edges`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

PyTorch's autograd engine cannot rely on a recursive DFS or a static pre-pass across CPU and GPU threads: a deep RNN or long unrolled loop overflows the call stack, and concurrent device queues need each node to become runnable the instant its last incoming gradient arrives. Dependency counting plus a `sequence_nr`-ordered `ReadyQueue` gives linear $O(V + E)$ scheduling, exact fan-out accumulation, and predictable newest-first memory reuse.
