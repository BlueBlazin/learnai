After this lesson, `forge` computes exact closed lifetime intervals `[birth, death]` for every runtime activation buffer in a scheduled `KernelPlan`, propagates view aliases back to their root materialized storage, and measures peak simultaneous live activation bytes. This lesson starts the static memory planning half of the `fusion-and-memory` module.

## What is already in your file

Your file includes `Graph`, `Node`, `TensorType`, `FusedKernel`, `KernelPlan`, `VIEW_OPS`, `fold_views`, `build_fused_plan`, and the given dataclass `LiveInterval(name, birth, death, nbytes, root)`.

Search the file for `# ---- Lesson 130: forge-liveness` to find `LiveInterval` and your three stubs (`resolve_buffer_root`, `compute_liveness`, and `peak_live_bytes`).

## Mental model

Before a static memory planner can assign physical byte offsets inside a single activation arena, it needs to know when each tensor buffer is born and when its last consumer finishes reading it.

Three rules govern activation lifetimes on a scheduled sequence of $T$ kernels indexed $0, 1, \dots, T - 1$:

1. **Closed intervals `[birth, death]`.** A kernel at step $t$ reads its inputs while writing its outputs. Both must occupy distinct memory at step $t$, so a buffer whose last read is at step $t$ overlaps with a buffer born at step $t$. Runtime (non-weight) graph inputs enter at step $0$. Graph outputs must survive past the last kernel, so their death step is $T$.
2. **Zero-copy view aliasing.** View ops (`reshape`, `permute`, `slice`, `expand`) allocate no memory of their own. They point into an underlying root materialized buffer. Every read of a view (whether as a kernel input or a graph output) extends the lifetime of its root buffer, and no separate `LiveInterval` is emitted for the view node. A `contiguous` copy materializes a new buffer and breaks the view chain.
3. **Immutable storage is excluded.** Weights (`attrs["is_weight"] == True`) and constants (`op == "const"`) live outside the per-call activation arena, so they never receive a `LiveInterval`.

> [!CHECK Suppose kernel 0 produces `m1`, kernel 1 reads `m1` to produce `m2`, and kernel 2 produces `m3`. The graph outputs are `m3` and `v_out = reshape(m1, (16,))`. What is the closed interval `[birth, death]` of `m1`?]
> `[0, 3]`. Even though kernel 1 is the last kernel that reads `m1`, `v_out` is a zero-copy view of `m1` returned as a graph output. That alias keeps `m1` live through exit step `len(plan.kernels) = 3`.

## Specification

```python
@dataclass(frozen=True)
class LiveInterval:
    name: str
    birth: int
    death: int
    nbytes: int
    root: str

def resolve_buffer_root(graph: Graph, name: str) -> str: ...

def compute_liveness(plan: KernelPlan) -> list[LiveInterval]: ...

def peak_live_bytes(intervals: list[LiveInterval]) -> int: ...
```

### `resolve_buffer_root(graph, name)`

- Follows zero-copy views starting from `name` to the underlying materialized root buffer name.
- If the current node has `"view_root"` in `node.attrs`, returns `str(node.attrs["view_root"])` immediately.
- Otherwise, while `node.op in VIEW_OPS`, advances to `node.inputs[0]` and repeats.
- Stops and returns the current node name as soon as it reaches a non-view node (such as an input, compute op, or `contiguous` copy).

### `compute_liveness(plan)`

- Does not mutate `plan` or `plan.graph`. Let `graph = plan.graph` and `num_steps = len(plan.kernels)`.
- Initializes every runtime graph input `inp in graph.inputs` with `not graph.nodes[inp].attrs.get("is_weight", False)` to `birth[inp] = 0` and `death[inp] = 0`.
- For each kernel at index `step` in `0 .. num_steps - 1`:
  - For each `inp in kernel.inputs`, resolves `root = resolve_buffer_root(graph, inp)`. Skips `root` if `graph.nodes[root].attrs.get("is_weight", False)` or `graph.nodes[root].op == "const"`. Otherwise sets `birth.setdefault(root, 0)` and updates `death[root] = max(death.get(root, step), step)`.
  - For each `out in kernel.outputs`, resolves `root = resolve_buffer_root(graph, out)`, sets `birth.setdefault(root, step)`, and updates `death[root] = max(death.get(root, step), step)`.
- For each `out in plan.outputs`, resolves `root = resolve_buffer_root(graph, out)`. Skips `root` if `graph.nodes[root].attrs.get("is_weight", False)` or `graph.nodes[root].op == "const"`. Otherwise sets `birth.setdefault(root, 0)` and sets `death[root] = num_steps`.
- Builds one `LiveInterval(name=name, birth=birth[name], death=death[name], nbytes=nbytes, root=name)` per tracked buffer, where `nbytes` is `node.type.nbytes` (or `0` if `node.type is None`).
- Returns the list sorted by `(birth, name)`.

### `peak_live_bytes(intervals)`

- Returns `0` if `intervals` is empty.
- Otherwise returns the maximum sum of `iv.nbytes` over all intervals with `iv.birth <= t <= iv.death`, across every integer execution step `t` from `0` through `max(iv.death for iv in intervals)`.

## Example

Consider a 3-matmul chain with a reshaped view of the first output returned alongside the final output:

- Inputs: `x` of shape `(4, 4)` (64 B, runtime), `w` of shape `(4, 4)` (`is_weight=True`, excluded).
- Nodes: `m1 = matmul(x, w)`, `v_out = reshape(m1, (16,))`, `m2 = matmul(m1, w)`, `m3 = matmul(m2, w)`.
- Graph outputs: `["m3", "v_out"]`.

`build_fused_plan(g)` produces 3 kernels: step 0 (`m1`), step 1 (`m2`), and step 2 (`m3`), with `plan.outputs == ["m3", "v_out"]`.

`compute_liveness(plan)` returns:

| `name` | `birth` | `death` | `nbytes` | `root` | reason |
|---|---|---|---|---|---|
| `m1` | `0` | `3` | `64` | `m1` | born at step 0, aliased by graph output `v_out` through step 3 |
| `x` | `0` | `0` | `64` | `x` | runtime input, last read at step 0 |
| `m2` | `1` | `2` | `64` | `m2` | born at step 1, last read at step 2 |
| `m3` | `2` | `3` | `64` | `m3` | born at step 2, graph output held through step 3 |

Live bytes at each step: step 0 has `x + m1 = 128`, step 1 has `m1 + m2 = 128`, step 2 has `m1 + m2 + m3 = 192`, and step 3 has `m1 + m3 = 128`. `peak_live_bytes` returns `192`.

## Constraints

- None of the functions may mutate `graph`, `plan`, or `intervals`.
- All returned `LiveInterval` fields and `peak_live_bytes` results are compared for exact equality.
- Every interval produced by `compute_liveness` satisfies `0 <= birth <= death <= len(plan.kernels)` and `root == name`.
- `resolve_buffer_root` must handle both view-folded graphs (with `attrs["view_root"]`) and raw graphs containing chained `VIEW_OPS`.

## Why this matters

Static memory planners in OpenXLA (`HeapSimulator` in `xla/service/heap_simulator/heap_simulator.h`), TVM, and TensorRT rely on exact liveness intervals to reuse GPU memory safely without runtime `malloc` calls. Missing a view alias causes a later kernel to overwrite a buffer that a reshaped or transposed tensor still points to, producing silent memory corruption that only appears under arena reuse.
