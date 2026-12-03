After this lesson, `forge` fuses elementwise epilogues (bias add, scalar scale, activation, and residual add) onto `matmul` kernels without ever fusing `matmul -> matmul`, merges independent same-shape `contiguous` copies, and schedules fused kernels to reduce peak live activation memory. This lesson completes the fusion half of the `fusion-and-memory` module.

## What is already in your file

Your file includes `Graph`, `Node`, `FusedKernel`, `KernelPlan`, `ELEMENTWISE_OPS`, `VIEW_OPS`, `check_partition_acyclic`, `_resolve_operand_view`, `_plan_from_clusters`, `fuse_reductions`, and `eval_plan`.

Search the file for `# ---- Lesson 120: forge-matmul-epilogue` to find the section banner and your four stubs (`_can_fuse_matmul_epilogue`, `fuse_matmul_epilogues`, `build_fused_plan`, and `schedule_kernels`).

## Mental model

A tiled GPU matrix multiplication holds each output tile $C[i, j]$ in per-thread registers before writing it to global memory. Any elementwise chain consuming $C$ at the exact same output shape (bias add, scalar scaling, `silu`/`relu`/`tanh`, residual add) can run on those register accumulators before the store, eliminating an entire read-write DRAM round-trip.

Two rules separate valid matmul epilogue fusion from illegal merges:

1. **One `matmul` per kernel, exact epilogue shape.** `matmul -> matmul` never fuses into one kernel because the second contraction needs a full row of the first output, not just one tile's register values. Likewise, an elementwise consumer that broadcasts to a larger output shape does not match the `matmul` tile iteration space and stays separate.
2. **Cycle legality and memory-aware scheduling.** Before merging a `matmul` cluster with an elementwise consumer, `check_partition_acyclic` prevents fusing across another unfused op (such as `m1 -> m2 -> e` with `m1 -> e`, where `e` can fuse onto `m2` but not `m1`). Once fused, different topological orders of the same kernel DAG can have very different peak live activation bytes. Running a ready kernel whose execution frees large intermediates (lowest `allocated_bytes - freed_bytes`) keeps peak activation memory low before static arena planning begins.

> [!CHECK Consider two independent branches feeding a final `add`: Branch A computes `big` (2048 B) then shrinks it to `small_a` (256 B); Branch B computes `med` (1024 B) then shrinks it to `small_b` (256 B). Why does running `med -> small_b -> big -> small_a` beat `big -> med -> small_a -> small_b`?]
> In `big -> med -> small_a -> small_b`, both `big` (2048 B) and `med` (1024 B) are live simultaneously before either is freed. Finishing one branch first frees its large intermediate before allocating the other branch's large intermediate, cutting peak live memory by 768 B.

## Specification

```python
def _can_fuse_matmul_epilogue(
    graph: Graph,
    mm_cluster: set[str],
    cand_cluster: set[str],
) -> bool: ...

def fuse_matmul_epilogues(graph: Graph) -> KernelPlan: ...

def build_fused_plan(graph: Graph) -> KernelPlan: ...

def schedule_kernels(plan: KernelPlan) -> KernelPlan: ...
```

### `_can_fuse_matmul_epilogue(graph, mm_cluster, cand_cluster)`

- Returns `True` if and only if all four conditions hold:
  1. `mm_cluster` contains exactly one node with `op == "matmul"`.
  2. Every node in `cand_cluster` has `op in ELEMENTWISE_OPS`.
  3. Every typed node in `cand_cluster` has shape equal to the `matmul` node's output shape (`cand_shapes == {mm_type.shape}`).
  4. At least one non-`const` operand of a node in `cand_cluster` resolves (via `_resolve_operand_view`) to a node in `mm_cluster`.

### `fuse_matmul_epilogues(graph)`

- Does not mutate `graph`. Starts from `base = fuse_reductions(graph)`, extracting `g = base.graph`, `clusters = [set(k.nodes) for k in base.kernels]`, and `kinds = [k.kind for k in base.kernels]`.
- **Pass 1 (matmul epilogues, fixed point):** merges an `"elementwise"` cluster `ci` into a `"matmul"` cluster `mi` whenever `_can_fuse_matmul_epilogue(g, clusters[mi], clusters[ci])` and `check_partition_acyclic(g, trial)` both hold. The merged cluster keeps `kind = "matmul"`. Never merges two `"matmul"` clusters or non-elementwise clusters into `"matmul"`.
- **Pass 2 (contiguous copy fusion, fixed point):** merges two `"contiguous"` clusters `i` and `j` when they share identical output shape and `check_partition_acyclic(g, trial)` is `True`.
- Packages the result with `_plan_from_clusters(g, clusters, kinds)`.

### `schedule_kernels(plan)`

- Reorders `plan.kernels` into a valid topological schedule that minimizes peak live runtime activation bytes, returning a new `KernelPlan(graph=plan.graph, kernels=scheduled, outputs=list(plan.outputs))` without mutating `plan`.
- Builds kernel dependencies from `k.inputs` (skipping `k.weight_inputs`) to the producing kernel of each buffer, tracking `remaining_uses[buf]` (count of kernels that read `buf`) and `out_roots = {_resolve_operand_view(graph, o)[0] for o in plan.outputs}`.
- Maintains the `ready` list of kernels whose dependencies are all scheduled. At each step, selects the ready kernel minimizing `(alloc_b - freed_b, -freed_b, idx)`, where:
  - `alloc_b` is the sum of `node.type.nbytes` over `k.outputs`.
  - `freed_b` is the sum of `node.type.nbytes` over `inp in k.inputs` that are not in `k.weight_inputs`, not in `out_roots`, and have `remaining_uses[inp] == 1` (this kernel is their last consumer).
  - `idx` is the kernel's index in `plan.kernels` (deterministic tie-break).
- Decrements `remaining_uses` for each input of the chosen kernel and enqueues newly ready consumers.

### `build_fused_plan(graph)`

- Runs the complete fusion and scheduling pipeline: `schedule_kernels(fuse_matmul_epilogues(graph))`.

## Example

Consider the two-layer MLP residual block: input `x` of shape `(2, 4)`, weights `w1` `(4, 4)`, `b1` `(4,)`, `w2` `(4, 4)`, and nodes `m1 = matmul(x, w1)`, `a1 = add(m1, b1)`, `s1 = silu(a1)`, `r1 = add(s1, x)`, `m2 = matmul(r1, w2)` (output `["m2"]`):

- `fuse_elementwise` groups `{a1, s1, r1}`.
- `fuse_matmul_epilogues` absorbs `{a1, s1, r1}` onto `m1` while keeping `m2` separate, producing **2** `"matmul"` kernels: `("m1", "a1", "s1", "r1")` and `("m2",)`.
- On `x = [[1.0, 0.0, -1.0, 2.0], [0.5, 1.0, 0.0, -0.5]]`, `w1 = I_4`, `b1 = [0.5, -0.5, 1.0, 0.0]`, `w2 = 2 * I_4`:
  - `eval_plan(build_fused_plan(g), inputs)[0][0]` is `[4.452724, -0.377541, -2.0, 7.523188]`.

## Constraints

- None of the functions may mutate `graph` or `plan`.
- Every kernel in a fused plan contains at most 1 `"matmul"` node, and the scheduled kernel sequence must respect all data dependencies.
- Float32 outputs from `eval_plan` must match `eval_graph` within `rtol=1e-4, atol=1e-5`.
- Cost checks assert minimal kernel counts for matmul epilogues and independent same-shape `contiguous` copies, and strict peak live activation byte bounds for `schedule_kernels`.

## Why this matters

GEMM epilogue fusion is the single largest fusion win in modern LLM inference: CUTLASS, cuBLASLt, OpenXLA (`GemmFusion`), and TorchInductor (`torch/_inductor/scheduler.py` template epilogue fusion) fold bias adds, GeLU/SiLU activations, scaling, and residual adds directly into the GEMM register writeback loop. Ordering the resulting kernel DAG by live-memory delta then minimizes peak scratchpad bytes before static arena allocation (`plan_arena`) assigns physical offsets.
