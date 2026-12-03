After this lesson, `forge` can solve maximum s-t flow and minimum cuts (`edmonds_karp`) and partition a joint forward-backward SSA graph into separate forward and backward graphs (`mincut_partition`) that minimize saved activation bytes while never recomputing banned heavy operations and always recomputing zero-copy views. This lesson completes the `compiler-ir` module.

## What is already in your file

Your file includes `Graph`, `Node`, `TensorType`, `VIEW_OPS`, `infer_types`, `eliminate_dead_code`, and `eval_graph`, plus Python's `math` and `collections.deque`. There are no new given definitions for this lesson.

Search the file for `# ---- Lesson 80: forge-mincut-partition ----` (or `forge-mincut-partition`) to find the section banner and your five stubs (`edmonds_karp`, `_find_tangent_closure`, `_node_save_cost`, `_build_partition_flow_graph`, and `mincut_partition`). The tests judge `edmonds_karp` and `mincut_partition`; the three underscored functions are suggested helper stubs.

## Mental model

During training, a joint graph contains both the forward pass (mapping activations and weights to outputs/loss) and the backward pass (mapping forward values plus loss tangents to parameter/input gradients). Every tensor saved across the forward-backward boundary consumes GPU memory until the backward pass finishes, whereas recomputing cheap elementwise or view operations inside backward trades a tiny amount of compute for large memory savings.

Following PyTorch's AOTAutograd partitioner, we cast "which activations to save vs. recompute" as a **minimum s-t cut** on a split-node flow network. Every node $X$ in the joint graph splits into two vertices $X_{\text{in}}$ and $X_{\text{out}}$:

| Flow edge | Capacity | Meaning |
|---|---|---|
| `source -> X_in` | $\infty$ | `X` must run in forward (inputs, constants, forward outputs, and `banned_ops` such as `matmul` that must never be recomputed). |
| `X_in -> X_out` | `save_cost(X)` | Cost in bytes to save `X`'s output tensor across the boundary: `0.0` for immutable weights (`is_weight=True`) and `const` nodes, $\infty$ for `VIEW_OPS` (always recompute views), and `float(X.type.nbytes)` for activation tensors. |
| `inp_out -> X_in` | $\infty$ | Data dependency (`X` consumes `inp`). Cannot be cut. |
| `X_in -> sink` | $\infty$ | `X` is in `tangent_closure` (depends on a tangent input, so it must run in backward). |

By the max-flow min-cut theorem, running `edmonds_karp` from `source` to `sink` finds the minimum-capacity cut separating `source` from `sink`. Because every data edge, banned-op pin, view edge, and tangent-closure edge has capacity $\infty$, a finite cut can only cut `X_in -> X_out` edges of saveable non-view forward nodes. A node `X` with `X_in` reachable from `source` in the final residual graph and `X_out` unreachable is a **cut (saved) node**. Any non-tangent forward node placed entirely on the sink side (neither `X_in` nor `X_out` reachable from `source`) is **recomputed in backward**.

> [!CHECK Consider a joint graph `x (1, 4)` (16 B) -> `h = expand(x, (4, 4))` (64 B view) -> `z = relu(h)` (64 B) -> `loss = sum(z)`, where backward computes `dz = mul(z, dy)` and `dx = sum(dz, dim=0)`. Which tensor does the min-cut save, and which forward ops run again in backward?]
> The min-cut saves `x` (16 B) instead of `z` (64 B). Because `h` is a view (save cost $\infty$) and `z` is a cheap unfrozen activation (save cost 64 B > 16 B), cutting `x_in -> x_out` yields a cut of 16 B. Both `h` and `z` land on the sink side and are recomputed in `bwd_graph`.

## Specification

```python
def edmonds_karp(
    capacities: dict[str, dict[str, float]],
    source: str,
    sink: str,
) -> tuple[float, set[str]]: ...

def mincut_partition(
    joint_graph: Graph,
    fwd_inputs: list[str] | set[str],
    tangent_inputs: list[str] | set[str],
    banned_ops: tuple[str, ...] = ("matmul",),
) -> tuple[Graph, Graph, list[str]]: ...
```

### `edmonds_karp(capacities, source, sink)`

- Takes a directed capacity adjacency map `capacities[u][v] = cap` with non-negative capacities (`math.inf` allowed). Does not mutate `capacities`.
- Uses BFS to find shortest augmenting paths in the residual graph, updating both forward (`residual[u][v] -= bottleneck`) and reverse (`residual[v][u] += bottleneck`) residual edges.
- If a path has infinite bottleneck (`math.isinf(bottleneck)`), sets `total_flow = math.inf` and stops without computing `inf - inf`.
- Returns `(total_flow, source_side)` where `source_side` is the set of vertices reachable from `source` via edges with residual capacity `> 0.0` in the final residual graph.

### `mincut_partition(joint_graph, fwd_inputs, tangent_inputs, banned_ops=("matmul",))`

- Does not mutate `joint_graph`; clones and runs `infer_types` first.
- Computes `tangent_closure`: all nodes reachable forward from `tangent_inputs` in topological order.
- Splits `joint_graph.outputs` into `fwd_outs` (not in `tangent_closure`) and `bwd_outs` (in `tangent_closure`), preserving order.
- Builds the split-node flow graph with the capacities from the table above:
  - Save cost is `0.0` for `is_weight=True` inputs and `const` nodes, `math.inf` for `op in VIEW_OPS` or untyped nodes, and `float(node.type.nbytes)` otherwise.
  - Pins `source -> X_in` with `math.inf` for every non-tangent node where `X in fwd_inputs`, `node.op in ("input", "const")`, `node.op in banned_ops`, or `X in fwd_outs`.
- Solves the min-cut with `edmonds_karp`, identifying cut candidates as non-tangent nodes with `X_in in source_side` and `X_out not in source_side`.
- Walks backward from `bwd_outs`, stopping at cut candidates (excluding `tangent_inputs`), to collect `saved_names` (in topological order) and all nodes needed by backward (including any non-saved forward nodes to recompute).
- Returns `(fwd_graph, bwd_graph, saved_names)`:
  - `fwd_graph`: contains all non-tangent nodes with outputs `[*fwd_outs, *saved_names]`, pruned with `eliminate_dead_code`.
  - `bwd_graph`: takes `saved_names` (preserving `is_weight` on saved weights) followed by `tangent_inputs` as inputs, recomputes any non-saved forward intermediates required by `bwd_outs`, sets outputs to `bwd_outs`, and prunes with `eliminate_dead_code`.

## Example

1. On flow graph `s -> {a: 10, b: 5}`, `a -> {b: 15, t: 5}`, `b -> {t: 10}`:
   `edmonds_karp(caps, "s", "t")` returns `max_flow = 15.0` with `"s" in source_side` and `"t" not in source_side`.
2. On the joint graph from the intuition check (`x (1, 4)` -> `h = expand(x, (4, 4))` -> `z = relu(h)` -> `loss = sum(z)`, and backward `dz = mul(z, dy)` -> `dx = sum(dz, dim=0, keepdim=True)` with `outputs = ["loss", "dx"]`):
   - `mincut_partition(g, ["x"], ["dy"])` returns `saved_names == ["x"]` (16 B instead of 64 B), `fwd_graph.outputs == ["loss", "x"]`, and `bwd_graph` recomputing `h` and `z`.
   - On `x = [[1.0, -2.0, 3.0, -0.5]]` and `dy = ones((4, 4))`, running `fwd_graph` then `bwd_graph` yields `loss = 16.0` and `dx = [[4.0, 0.0, 12.0, 0.0]]`, matching `eval_graph` on the joint graph.

## Constraints

- Neither `edmonds_karp` nor `mincut_partition` may mutate its inputs.
- Both `fwd_graph` and `bwd_graph` must pass `validate()`, and running `fwd_graph` followed by `bwd_graph` must match `eval_graph(joint_graph, ...)` within `rtol=1e-4`, `atol=1e-6`.
- Property and cost tests verify: no `banned_ops` appear in `bwd_graph`, no `VIEW_OPS` appear in `saved_names`, weights (`is_weight=True`) incur zero save cost, and total saved activation bytes equal the exact min-cut optimum.

## Why this matters

PyTorch's AOTAutograd (`torch/_functorch/partitioners.py`, `min_cut_rematerialization_partition`) uses this exact split-node min-cut formulation during `torch.compile` training. Automatically recomputing cheap activations (`relu`, `silu`, `expand`, `rsqrt`) inside fused backward kernels while never recomputing `matmul` or `conv` cuts training activation VRAM substantially with minimal runtime overhead.
