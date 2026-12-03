## The idea

Static arena allocation packs all intermediate activation buffers into a single contiguous allocation. Two buffers can share byte addresses if and only if they are never live at the same execution step. Computing exact liveness intervals therefore determines both safety (never overwriting live data) and memory efficiency (freeing dead buffers as soon as their last consumer finishes).

Four invariants define exact liveness on a scheduled `KernelPlan`:

1. **View alias resolution (`resolve_buffer_root`).** A view op (`reshape`, `permute`, `slice`, `expand`) shares the storage of its source buffer. Following `attrs["view_root"]` (populated by `fold_views`) or walking `node.inputs[0]` across `VIEW_OPS` maps every view node to its single materialized root buffer. Any `contiguous` copy stops the walk because it allocates fresh storage.
2. **Closed `[birth, death]` intervals.** At step `step`, kernel `plan.kernels[step]` reads its inputs while writing its outputs. Both must remain allocated simultaneously during that step, so intervals are closed on both ends.
3. **Storage class separation.** Weights (`is_weight=True`) and constants (`op == "const"`) live in persistent read-only storage rather than the per-invocation activation arena, so `compute_liveness` excludes them even when referenced directly or through views.
4. **Graph output extension.** Every non-weight, non-constant graph output (or its resolved view root) stays live through `num_steps = len(plan.kernels)` so the caller can read final results after the last kernel completes.

## Reference solution (Python)

```python
def resolve_buffer_root(graph: Graph, name: str) -> str:
    cur = name
    while True:
        node = graph.nodes[cur]
        if "view_root" in node.attrs:
            return str(node.attrs["view_root"])
        if node.op in VIEW_OPS:
            cur = node.inputs[0]
        else:
            return cur


def compute_liveness(plan: KernelPlan) -> list[LiveInterval]:
    graph = plan.graph
    num_steps = len(plan.kernels)
    birth: dict[str, int] = {}
    death: dict[str, int] = {}

    for inp in graph.inputs:
        node = graph.nodes[inp]
        if node.attrs.get("is_weight", False):
            continue
        birth[inp] = 0
        death[inp] = 0

    for step, kernel in enumerate(plan.kernels):
        for inp in kernel.inputs:
            root = resolve_buffer_root(graph, inp)
            if graph.nodes[root].attrs.get("is_weight", False) or graph.nodes[root].op == "const":
                continue
            birth.setdefault(root, 0)
            death[root] = max(death.get(root, step), step)
        for out in kernel.outputs:
            root = resolve_buffer_root(graph, out)
            birth.setdefault(root, step)
            death[root] = max(death.get(root, step), step)

    for out in plan.outputs:
        root = resolve_buffer_root(graph, out)
        if graph.nodes[root].attrs.get("is_weight", False) or graph.nodes[root].op == "const":
            continue
        birth.setdefault(root, 0)
        death[root] = num_steps

    intervals: list[LiveInterval] = []
    for name in sorted(birth, key=lambda k: (birth[k], k)):
        nd = graph.nodes[name]
        nbytes = nd.type.nbytes if nd.type is not None else 0
        intervals.append(
            LiveInterval(
                name=name,
                birth=birth[name],
                death=death[name],
                nbytes=nbytes,
                root=name,
            )
        )
    return intervals


def peak_live_bytes(intervals: list[LiveInterval]) -> int:
    if not intervals:
        return 0
    max_step = max(iv.death for iv in intervals)
    peak = 0
    for t in range(max_step + 1):
        live = sum(iv.nbytes for iv in intervals if iv.birth <= t <= iv.death)
        peak = max(peak, live)
    return peak
```

## Common mistakes

- **Including weight tensors in activation liveness** (`includes_weights`): allocates arena space for immutable model parameters (`is_weight=True`), inflating peak activation bytes and mixing read-only weights into the writable workspace.
- **Skipping view alias resolution** (`no_view_aliasing`): fails to trace view ops (`reshape`, `permute`, `slice`, `expand`) back to their root buffer, causing a root buffer to die early while a view output or later consumer still aliases it.
- **Forgetting to extend graph outputs to `len(plan.kernels)`** (`drops_output_extension`): lets an early-produced graph output die before program exit so the arena planner can overwrite its slot during later kernels.
- **Using half-open intervals in `peak_live_bytes`** (`half_open_peak_bytes`): checking `iv.birth <= t < iv.death` misses single-step buffers `[t, t]` and ignores overlap between a kernel's dying input and its newly born output at step `t`.
- **Sorting intervals by name instead of `(birth, name)`** (`wrong_interval_sort`): breaks the canonical birth-ordered contract expected by downstream inspection and tests.
- **Forgetting to exclude `const` nodes** (`skips_const_exclusion`): emits activation intervals for constant tensors referenced by kernels or graph outputs.

## Complexity

Let $T$ be the number of kernels, $B$ the number of tracked buffers, and $P$ the total number of kernel input/output ports. `resolve_buffer_root` takes $O(1)$ on view-folded graphs (direct `view_root` lookup) and $O(L)$ for an unfolded chain of $L$ view ops. `compute_liveness` runs in $O(P + B \log B)$ time and $O(B)$ space. `peak_live_bytes` runs in $O(T \cdot B)$ time (or $O(B \log B)$ with an event sweep line).

## In the wild

OpenXLA's `HeapSimulator` (`xla/service/heap_simulator/heap_simulator.h` and `xla/service/heap_simulator/heap_simulator.cc`) computes buffer live ranges over a scheduled HLO instruction sequence before handing them to `GlobalDecreasingSizeBestFitHeap`. Like `forge`, XLA tracks alias-resolved logical buffers through its points-to / `HloDataflowAnalysis` pass so zero-copy `Bitcast`, `Reshape`, and `Slice` aliases extend their root buffer's live range, and pins root-instruction outputs live until program exit.

**The same.** Both `forge` and OpenXLA resolve zero-copy view aliases onto their root storage, keep inputs and outputs simultaneously live at the defining/consuming step, separate immutable constants/parameters from dynamic activation buffers, and extend graph outputs to the end of the schedule.

**Different.** OpenXLA also models `while`-loop carried buffers, in-place buffer aliasing (`input_output_alias_config` for scatter/dynamic-update-slice), and asynchronous collective lifetimes that span multiple host-initiated steps. `forge` models straight-line acyclic `KernelPlan` schedules with closed integer step intervals.
