## The idea

A Static Single Assignment (SSA) graph separates value definition from execution order. Every `Node` is stored in `Graph.nodes` under a unique name, references its operands by name in `node.inputs`, and never mutates an existing value. Keeping construction (`add_input`, `add_const`, `add_node`), structural validation (`topo_sort`, `validate`), and execution (`eval_graph`) separate lets every later compiler pass rewrite the graph freely and then re-verify both structure and numerical equivalence.

Two small invariants prevent the most common bugs:

- **Deduplicate multi-edges.** A node such as `mul(x, x)` consumes `x` twice. `users("x")` must list that consumer once, and Kahn's algorithm in `topo_sort` must count only distinct producers when computing `indegree`, or the consumer's indegree will stay at `1` after visiting `x` and falsely trigger a cycle error.
- **Keep IR dtypes exact.** The IR has exactly three dtypes (`bool < int64 < float32`). Check `bool` before `int` in `add_const` (because `bool` subclasses `int` in Python), promote `div` and transcendental unary ops to `float32`, and promote `sum` on `bool` to `int64`.

## Reference solution (Python)

`add_input`, `add_const`, `add_node`, and `set_outputs` enforce uniqueness and valid op/dtype names while storing contiguous arrays and `TensorType` metadata. `topo_sort` runs Kahn's algorithm with a `deque` initialized from `self.nodes` in insertion order so the schedule is deterministic:

```python
def topo_sort(self) -> list[str]:
    indegree: dict[str, int] = {name: 0 for name in self.nodes}
    consumers: dict[str, list[str]] = {name: [] for name in self.nodes}
    for name, node in self.nodes.items():
        seen: set[str] = set()
        for inp in node.inputs:
            if inp not in self.nodes:
                raise GraphError(f"node {name!r} references unknown input {inp!r}")
            if inp not in seen:
                seen.add(inp)
                indegree[name] += 1
                consumers[inp].append(name)
    queue: deque[str] = deque(name for name, deg in indegree.items() if deg == 0)
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in consumers[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(self.nodes):
        raise GraphError("graph contains a cycle")
    return order
```

`validate` checks `node.name == key`, `node.op in ALL_OPS`, output membership, and delegates missing-input and cycle detection to `topo_sort()`. `eval_graph` validates, walks `topo_sort()`, dispatches each op to NumPy with explicit `bool < int64 < float32` promotion, resolves `-1` dimensions in `expand` by right-aligning against `x.shape`, and returns `[np.asarray(env[out]) for out in graph.outputs]`.

## Common mistakes

- **Counting duplicate inputs twice in `topo_sort`** (`duplicate_input_cycle`): causes `mul(x, x)` to retain indegree 1 after `x` is popped, falsely raising a cycle `GraphError`.
- **Returning duplicate entries from `users`** (`users_duplicates`): iterating over `n.inputs` instead of checking `name in n.inputs` lists a node twice when it consumes `name` twice.
- **Wrong sign in `silu`** (`silu_wrong_sign`): computing `x / (1 + exp(x))` instead of `x / (1 + exp(-x))` flips the sigmoid gate.
- **Not resolving `-1` in `expand`** (`expand_ignores_neg_one`): `np.broadcast_to` rejects `-1` entries, whereas PyTorch `expand` keeps the right-aligned input axis size.
- **Skipping `topo_sort` inside `validate`** (`validate_skips_cycles`): lets cyclic graphs and dangling input references pass validation silently.
- **Checking `int` before `bool` in `add_const`** (`add_const_bool_as_int`): because `isinstance(True, int)` is `True` in Python, boolean constants get stored as `int64`.

## Complexity

Let $V = |\text{nodes}|$ and $E = \sum_{n \in V} |\text{inputs}(n)|$. `users` runs in $O(V + E)$ time. `topo_sort` and `validate` run in $O(V + E)$ time and $O(V + E)$ memory. `eval_graph` executes each node once in topological order, proportional to total tensor elements processed.

## In the wild

PyTorch 2.15 implements the same split across `torch/fx/graph.py` (`Graph`, `Graph.lint`) and `torch/fx/interpreter.py` (`Interpreter.run`).

**The same.** Both `forge.Graph` and `torch.fx.Graph` represent SSA values as named nodes, validate producer-consumer integrity and acyclicity before running passes, and include a reference interpreter that walks nodes in topological order to check lowering and optimizations.

**Different.** `torch.fx.Graph` stores nodes in a doubly-linked list kept in topological order at all times (with `Node.users` maintained incrementally as an ordered dict), so `Interpreter.run` iterates the linked list directly without running Kahn's algorithm on each call. `forge` uses a plain `dict[str, Node]` plus an explicit `topo_sort`, keeping pass authoring simple while guaranteeing determinism.
