## The idea

Static topological sorting (`Engine._run_topo`) walks the entire graph twice: once to build a fixed list, and once to execute it. Dynamic Kahn's scheduling replaces that fixed list with two invariants that hold throughout the backward loop:

1. **Dependency invariant.** Before execution begins, `compute_dependencies` counts the exact number of incoming edges `deps[n]` for every reachable node `n` in one iterative $O(V + E)$ pass. Each time a consumer finishes and processes edge `(u -> v)`, `deps[v]` decrements by `1`. Thus `deps[v]` reaches `0` at the exact moment every reachable consumer of `v` has delivered its contribution into `buffers[v]`.
2. **Newest-first priority invariant.** Among all nodes currently ready (`deps[n] == 0`), `ReadyQueue` always pops the one with the largest `sequence_nr`. Because `sequence_nr` increases monotonically during the forward pass, popping the highest number executes reverse-chronologically, which pairs with eager variable release in the next lesson to free recent activations first.

## Reference solution (Python)

```python
class InputBuffer:
    def __init__(self, num_inputs):
        self.slots = [None] * num_inputs

    def add(self, slot, grad):
        if grad is None:
            return
        if self.slots[slot] is None:
            self.slots[slot] = grad
        else:
            self.slots[slot] = self.slots[slot] + grad

    def to_tuple(self):
        return tuple(self.slots)


class ReadyQueue:
    def __init__(self):
        self._heap = []
        self._tie = 0

    def push(self, node):
        heapq.heappush(self._heap, (-node.sequence_nr, self._tie, node))
        self._tie += 1

    def pop(self):
        _, _, node = heapq.heappop(self._heap)
        return node

    def __bool__(self):
        return bool(self._heap)

    def __len__(self):
        return len(self._heap)


def compute_dependencies(roots, needed=None):
    deps = {}
    visited = set()
    stack = []
    for root in roots:
        if root is None:
            continue
        if needed is not None and root not in needed:
            continue
        if root not in visited:
            visited.add(root)
            deps.setdefault(root, 0)
            stack.append(root)
    while stack:
        node = stack.pop()
        for edge in node.next_edges:
            child = edge.function
            if child is None:
                continue
            if needed is not None and child not in needed:
                continue
            deps[child] = deps.get(child, 0) + 1
            if child not in visited:
                visited.add(child)
                stack.append(child)
    return deps
```

In `Engine._run_ready_queue`, `_grad_enabled` is saved and set to `bool(create_graph)` inside a `try ... finally` block. Root gradients are seeded into `InputBuffer` instances, zero-dependency roots are pushed into `ReadyQueue`, and each popped node runs `apply(*slots)`, un-broadcasts any shape mismatch with `sum_to_size`, delivers each non-`None` input gradient to `buffers[child].add(edge.input_nr, g_in)`, and pushes `child` as soon as `deps[child] == 0`. `Engine.backward` dispatches directly to `Engine._run_ready_queue`.

## Common mistakes

- **Popping oldest-first with a min-heap** (`min_heap_oldest_first`): pushing `(node.sequence_nr, ...)` runs older nodes before newer ones, breaking PyTorch's newest-first scheduling order.
- **Re-expanding visited nodes in `compute_dependencies`** (`overcounts_diamond_deps`): pushing an already-visited child back onto the traversal stack counts its outgoing edges once per path on a diamond, so downstream dependency counts never reach zero and leaf gradients are silently dropped.
- **Recursive `compute_dependencies`** (`recursive_compute_dependencies`): overflows Python's default recursion limit on deep chains such as the 10,000-node test.
- **Overwriting instead of summing in `InputBuffer.add`** (`input_buffer_overwrites`): loses earlier contributions on fan-out (`x * x` or diamonds).
- **Running a node before `deps[child] == 0`** (`runs_node_before_deps_zero`): pushes a shared node onto `ReadyQueue` as soon as its first gradient arrives, running `apply` prematurely with partial gradients and executing it multiple times.
- **Skipping central `sum_to_size` un-broadcasting** (`skips_sum_to_size`): passes a broadcasted gradient shape directly into a smaller leaf or parent node.
- **Leaving `Engine.backward` wired to `_run_topo`** (`backward_still_calls_topo`): ignores `ReadyQueue` priority order and future flags (`retain_graph`, `create_graph`, `accumulate_grad`).
- **Leaking `_grad_enabled` on exception** (`leaks_grad_enabled_on_error`): leaving `_grad_enabled = False` after a failing `backward()` silently disables gradient tracking for all subsequent forward code.
- **Importing a forbidden library** (`uses_torch`): violates the pure-`dyad` constraint.

## Complexity

For a subgraph with $V$ reachable nodes and $E$ edges, `compute_dependencies` runs in $O(V + E)$ time and $O(V)$ memory with zero call-stack recursion. Each node is pushed to and popped from `ReadyQueue` at most once, so scheduling overhead is $O(V \log V + E)$ time and $O(V)$ memory.

## In the wild

PyTorch 2.15 implements this exact scheduler across four headers under `torch/csrc/autograd/`:

- **`engine.h`**: defines `struct NodeTask` (wrapping a `Node*` and its `InputBuffer`), `struct CompareNodeTaskTime` (which orders a `std::priority_queue` by `getReentrantDepth()` first and then `t1.fn_->sequence_nr() < t2.fn_->sequence_nr()`, so higher `sequence_nr` pops first), `struct ReadyQueue`, and `Engine::compute_dependencies(Node* root, GraphTask& task, uint64_t min_topo_nr)`.
- **`graph_task.h`**: `GraphTask` holds `std::unordered_map<Node*, InputBuffer> not_ready_` and `std::unordered_map<Node*, int> dependencies_` protected by a mutex.
- **`input_buffer.h`**: `struct InputBuffer` stores per-slot `Variable` entries and accumulates incoming gradients via `InputBuffer::add(size_t pos, Variable&& var, ...)`.
- **`node.h`**: assigns each `Node` a thread-local monotonically increasing `sequence_nr()` at construction time.

**The same.** Both engines count incoming edges iteratively, buffer partial gradients per `(node, input_nr)` slot until the dependency count reaches zero, and pop the highest-`sequence_nr` ready node first.

**Different.** PyTorch maintains one `ReadyQueue` per device (plus worker threads for CUDA/XLA streams) and uses `topological_nr` (`min_topo_nr`) inside `compute_dependencies` to skip branches that cannot reach requested `inputs`, whereas `nabla` runs single-threaded on one `ReadyQueue` and will add explicit input-subgraph pruning in `nabla-grad-function`.
