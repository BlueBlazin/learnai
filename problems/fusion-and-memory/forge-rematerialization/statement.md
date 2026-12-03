After this lesson, `forge` schedules an SSA `Graph` under a hard peak activation memory budget (`memory_budget_bytes`) by evicting cheap recomputable tensors when memory is tight and rematerializing them on demand before later consumers, verifying peak bytes and FLOPs and executing the resulting step-by-step schedule. This lesson completes the `fusion-and-memory` module.

## What is already in your file

Your file includes `Graph`, `Node`, `GraphError`, `VIEW_OPS`, `REDUCE_OPS`, `infer_types`, `eval_graph`, `_eval_single_node_via_graph(node, const_inputs)`, and the given definitions `MemoryBudgetError(GraphError)` and `RematStep(action, name)`.

Search the file for `# ---- Lesson 150: forge-rematerialization` to find `MemoryBudgetError`, `RematStep`, and your four stubs (`estimate_op_flops`, `verify_remat_schedule`, `eval_remat_schedule`, and `schedule_with_budget`).

## Mental model

Static arena planning reuses dead memory, but it cannot push peak memory below the maximum sum of simultaneously live tensors. When a deep residual or skip-connection graph exceeds a hard device budget $M$, the compiler must trade extra compute for lower peak memory: **evict** an intermediate activation tensor before a memory-hungry region and **rematerialize** (recompute) it later when a downstream consumer needs it.

Three rules govern budgeted rematerialization on a typed SSA graph:

1. **Permanent vs. evictable tensors.** Graph inputs and `const` nodes are permanent (never evicted) so every intermediate remains recomputable from its ancestors. Weights (`is_weight=True`), `const` nodes, and zero-copy views (`VIEW_OPS`) count as `0` bytes toward the activation budget; all other tensors count as `node.type.nbytes`.
2. **Explicit `compute` and `free` actions.** A schedule is an ordered list of `RematStep("compute", name)` and `RematStep("free", name)` steps. Computing `name` requires every operand in `node.inputs` to be live at that moment; after adding `name` to the live set, total live activation bytes must not exceed `memory_budget_bytes`. Every graph output must be live when the schedule finishes.
3. **FLOP-aware victim selection.** Before evicting a still-needed tensor, always free dead tensors (those not needed by any remaining target or graph output). When eviction is still required, keep the current node's already-prepared operands pinned, prefer non-outputs over graph outputs, and evict the tensor with the lowest **recompute cost per byte freed** (`recompute_flops / nbytes`). Evicting a cheap `relu` (1 FLOP/element) instead of a `matmul` ($2K$ FLOPs/element) of the same size saves orders of magnitude in recomputed work.

> [!CHECK Suppose `x` `(4, 8)` (128 B) feeds `cheap = relu(x)` (128 B, 32 FLOPs), `heavy = matmul(x, w1)` (128 B, 512 FLOPs), and `b1 = silu(x) -> b2 = tanh(b1)`. Before computing `b2` under a 512 B budget (4 tensors max), `x`, `cheap`, `heavy`, and `b1` are all live. Which tensor should be evicted, and how many extra FLOPs does that cost?]
> Evict `cheap` (`relu`), not `heavy` (`matmul`). Both free 128 B, but recomputing `cheap` later costs only 32 FLOPs compared to 512 FLOPs for `heavy`.

## Specification

```python
class MemoryBudgetError(GraphError): ...

@dataclass(frozen=True)
class RematStep:
    action: str  # "compute" | "free"
    name: str

def estimate_op_flops(node: Node, graph: Graph) -> int: ...

def verify_remat_schedule(
    graph: Graph,
    schedule: list[RematStep],
    memory_budget_bytes: int,
) -> tuple[int, int]: ...

def eval_remat_schedule(
    graph: Graph,
    schedule: list[RematStep],
    inputs: dict[str, np.ndarray],
) -> list[np.ndarray]: ...

def schedule_with_budget(graph: Graph, memory_budget_bytes: int) -> list[RematStep]: ...
```

### `estimate_op_flops(node, graph)`

Returns a non-negative integer FLOP estimate for a typed `node` inside `graph`:

| `node.op` | FLOP estimate |
|---|---|
| `"input"`, `"const"`, or in `VIEW_OPS` | `0` |
| `"matmul"` | `2 * node.type.numel * graph.nodes[node.inputs[0]].type.shape[-1]` |
| in `REDUCE_OPS` (`"sum"`, `"amax"`) | `graph.nodes[node.inputs[0]].type.numel` |
| `"exp"`, `"log"`, `"sqrt"`, `"rsqrt"`, `"silu"`, `"tanh"`, `"pow"` | `4 * node.type.numel` |
| all other ops (`add`, `sub`, `mul`, `div`, `neg`, `relu`, `where`, `contiguous`, ...) | `node.type.numel` |

### `verify_remat_schedule(graph, schedule, memory_budget_bytes)`

- Does not mutate `graph`. Runs `typed = infer_types(graph.clone())`.
- Initializes `live` with all `typed.inputs` and all `"const"` nodes. Sums `nd.type.nbytes` over non-weight inputs into `live_bytes`. If initial `live_bytes > memory_budget_bytes`, raises `MemoryBudgetError`.
- Simulates each `step` in `schedule`:
  - Raises `GraphError` if `step.name not in typed.nodes` or `step.action not in ("compute", "free")`.
  - `"compute"`: verifies every `inp in nd.inputs` is in `live` (else raises `GraphError`). If `step.name` is not already in `live`, adds it and adds its activation byte size (`0` for `VIEW_OPS`, `"const"`, or `is_weight=True`; otherwise `nd.type.nbytes`). Adds `estimate_op_flops(nd, typed)` to `total_flops`, updates `peak`, and raises `MemoryBudgetError` if `live_bytes > memory_budget_bytes`.
  - `"free"`: raises `GraphError` if `step.name not in live`. Removes `step.name` from `live` and subtracts its activation byte size.
- After the loop, verifies every `out in typed.outputs` is in `live` (else raises `GraphError`).
- Returns `(peak, total_flops)`.

### `eval_remat_schedule(graph, schedule, inputs)`

- Initializes `env` with `np.asarray(inputs[inp])` for every `inp in graph.inputs` and `np.asarray(nd.attrs["value"])` for every `"const"` node.
- For each `step` in `schedule`:
  - `"compute"`: evaluates `nd = graph.nodes[step.name]` with `_eval_single_node_via_graph(nd, {inp: env[inp] for inp in nd.inputs})` and stores `env[step.name]`.
  - `"free"`: removes `step.name` from `env` (`env.pop(step.name, None)`).
  - Any other `step.action`: raises `GraphError`.
- Returns `[np.asarray(env[o]) for o in graph.outputs]`.

### `schedule_with_budget(graph, memory_budget_bytes)`

- Does not mutate `graph`.
- Graph inputs and `"const"` nodes remain permanent and are never freed.
- Builds a valid list of `RematStep` actions whose peak live activation bytes never exceed `memory_budget_bytes`, passing `verify_remat_schedule(graph, schedule, memory_budget_bytes)`.
- Raises `MemoryBudgetError` when no valid schedule can fit within `memory_budget_bytes` (for example, when runtime inputs alone exceed the budget or a node's required pinned operands plus its output exceed the budget).
- Avoids unnecessary recomputation when the budget is generous, and evicts cheap recomputable intermediates before expensive ops (such as `matmul`) when forced to evict.

## Example

Consider a double-skip chain over float32 vectors of shape `(16,)` (64 B each):

- `x` input (64 B, permanent)
- `a = relu(x)` (16 FLOPs), `b = silu(a)` (64 FLOPs), `c = tanh(b)` (64 FLOPs), `d = exp(c)` (64 FLOPs)
- `s1 = add(b, d)` (16 FLOPs), `out = add(a, s1)` (16 FLOPs), output `["out"]`.

Baseline total FLOPs without rematerialization is `240`. Computing `d` without eviction requires `x`, `a`, `b`, `c`, and `d` live simultaneously (`320 B`).

Under `memory_budget_bytes = 256` (at most 4 tensors live at once):

1. Compute `a`, `b`, `c` (live: `x, a, b, c` = 256 B).
2. Evict `a` (lowest recompute cost: 16 FLOPs / 64 B), compute `d` (live: `x, b, c, d` = 256 B), and free dead `c`.
3. Compute `s1 = add(b, d)` (live: `x, b, d, s1` = 256 B), and free dead `b` and `d`.
4. Rematerialize `a = relu(x)` (+16 FLOPs), compute `out = add(a, s1)` (live: `x, s1, a, out` = 256 B), and free `a` and `s1`.

`verify_remat_schedule` returns `peak = 256`, `total_flops = 256`. On `x = np.linspace(-1.0, 2.0, 16, dtype=np.float32)`, `eval_remat_schedule` matches `eval_graph` exactly (`out[:4] = [1.0, 1.0, 1.0, 1.0]` and `out[-4:] = [4.767888, 5.317065, 5.836210, 6.328448]`).

## Constraints

- None of the functions may mutate `graph`.
- Float32 outputs from `eval_remat_schedule` must match `eval_graph` within `rtol=1e-4, atol=1e-5`.
- `schedule_with_budget` is judged by schedule validity, budget adherence (`peak <= memory_budget_bytes`), exact numerical evaluation, and FLOP cost bounds rather than a single fixed sequence of `RematStep`s.
- Cost checks require zero extra FLOPs under generous budgets and evicting cheap elementwise tensors rather than expensive `matmul`s under tight budgets (`total_flops <= 1024` on the 864-FLOP cheap-vs-heavy graph).

## Why this matters

Activation checkpointing and rematerialization allow training and long-context inference to fit inside fixed GPU HBM limits. Chen et al. (2016, arXiv:1604.06174) showed that checkpointing every $\sqrt{n}$ layers cuts peak memory of an $n$-layer network from $O(n)$ to $O(\sqrt{n})$ for roughly one extra forward pass, while Checkmate (Jain et al. 2020, arXiv:1910.02653) and OpenXLA's `HloRematerialization` generalize this compute-memory tradeoff to arbitrary DAGs with skip connections and non-uniform operator costs.
