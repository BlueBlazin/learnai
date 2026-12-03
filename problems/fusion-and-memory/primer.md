In this module you extend `forge.py` from an optimized SSA graph IR into a fused, memory-planned execution engine across seven CPU lessons. When the module is complete, `forge` checks cycle-free fusion legality, fuses elementwise chains, reduction prologues and epilogues, and matmul epilogues into `FusedKernel` plans, schedules kernels to reduce peak activation bytes, tracks view-aliased buffer lifetimes, packs activations into a single 256-byte-aligned static arena, and rematerializes cheap tensors when live memory would exceed a fixed byte budget:

```python
import forge

# 1. Fuse elementwise ops, reductions, and matmul epilogues, then schedule kernels
plan = forge.build_fused_plan(graph)
out = forge.eval_plan(plan, inputs)

# 2. Compute view-aliased buffer lifetimes and pack a 256-byte-aligned static arena
intervals = forge.compute_liveness(plan)
arena = forge.plan_arena(intervals, align=256)

# 3. Schedule execution under a hard peak-memory budget with rematerialization
steps = forge.schedule_with_budget(graph, memory_budget_bytes=65_536)
```

The next module (`compiler-codegen`) lowers these fused kernels and static arena offsets into executable WebGPU (`WGSL`) compute shaders.

## 1. Cycle-free fusion legality

Operator fusion merges multiple SSA nodes into one atomic `FusedKernel` so intermediate values stay in registers or shared memory instead of round-tripping through global DRAM. Not every pair of nodes can merge legally.

In a dataflow DAG, contracting two clusters $A$ and $B$ into one atomic cluster $U = A \cup B$ is legal only if no external node $X \notin U$ lies on a directed path $u \to^+ X \to^+ v$ with $u, v \in U$. If such an $X$ exists, contracting $U$ creates a directed cycle $U \to^+ X \to^+ U$, making execution impossible because $U$ and $X$ each depend on the other.

- **`ReachabilityMap`** precomputes strict ancestor and descendant sets across the DAG for $O(1)$ reachability queries.
- **`can_fuse_clusters`** tests the pairwise convexity condition for merging two clusters.
- **`check_partition_acyclic`** runs topological sort over the full contracted quotient graph, catching multi-cluster cycles that pairwise convexity alone cannot rule out.

## 2. Fusion passes and kernel scheduling

`forge` lowers a view-folded SSA graph into a `KernelPlan` through three layered fusion passes followed by memory-aware scheduling:

| pass | what merges | what stays separate |
|---|---|---|
| `fuse_elementwise` | vertical producer-consumer chains and horizontal sibling multi-output ops sharing an output shape | `matmul`, reductions (`sum`, `amax`), `contiguous`, and mismatched shapes |
| `fuse_reductions` | elementwise prologues (reduction input shape), scalar epilogues (reduction output shape), and last-axis broadcast row epilogues | any second reduction op (at most one reduction per kernel) |
| `fuse_matmul_epilogues` | elementwise epilogues (bias add, scale, activation, residual add) matching the `matmul` output shape, plus independent same-shape `contiguous` copies | `matmul -> matmul` chains and reductions |

Zero-copy views (`reshape`, `permute`, `slice`, `expand`) are never emitted as kernels. Instead, `_resolve_operand_view` folds each view chain into a `(root_buffer, ViewDescriptor)` input binding on the consuming `FusedKernel`. After fusion, `schedule_kernels` picks ready kernels by lowest net live-memory delta (`allocated_bytes - freed_bytes`) to shrink peak runtime activation memory before layout planning begins.

## 3. Liveness, static arena planning, and rematerialization

Static ML compilers replace runtime `malloc` and `free` calls with a single pre-allocated workspace arena whose offsets are fixed at compile time:

- **View-aliased buffer liveness (`compute_liveness`).** Each runtime activation buffer gets a closed lifetime interval `[birth, death]` in kernel-step coordinates. Because zero-copy views share storage with their base allocation, any use of a view extends the death step of its root buffer. Graph outputs stay live through the final step, while immutable weights live outside the activation arena.
- **Decreasing-size best-fit arena allocation (`plan_arena`).** Following OpenXLA's `GlobalDecreasingSizeBestFitHeap`, buffer sizes round up to 256-byte alignment and are placed largest-first into the tightest non-overlapping byte gap among concurrently live buffers. Placing large tensors first avoids fragmenting the arena with small temporaries.
- **Budgeted rematerialization (`schedule_with_budget`).** When peak live memory still exceeds `memory_budget_bytes`, the scheduler frees cheap recomputable activations (preferring lowest FLOPs-per-byte ratio) and emits explicit recompute steps before later consumers need them, guaranteeing the budget holds at every step.

## 4. The lessons

| order | lesson | what you build |
|---|---|---|
| 1 | `forge-fusion-legality` | `ReachabilityMap`, pairwise cycle legality `can_fuse_clusters`, and quotient DAG check `check_partition_acyclic` |
| 2 | `forge-elementwise-fusion` | `_toposort_clusters`, `_build_kernel_from_cluster`, `eval_plan`, and vertical plus horizontal `fuse_elementwise` |
| 3 | `forge-reduction-fusion` | `_reduction_outer_shape`, `_can_fuse_into_reduction`, and prologue/epilogue `fuse_reductions` |
| 4 | `forge-matmul-epilogue` | `_can_fuse_matmul_epilogue`, `fuse_matmul_epilogues`, `build_fused_plan`, and memory-aware `schedule_kernels` |
| 5 | `forge-liveness` | `resolve_buffer_root`, view-aliased `compute_liveness`, and `peak_live_bytes` |
| 6 | `forge-memory-planner` | `align_up`, `intervals_overlap`, decreasing-size best-fit `plan_arena`, and `verify_arena_plan` |
| 7 | `forge-rematerialization` | `estimate_op_flops`, `verify_remat_schedule`, `eval_remat_schedule`, and `schedule_with_budget` |

## 5. How the lessons work

- **One growing file.** Every lesson continues your `forge.py` from `compiler-ir`. Submitting a lesson runs its own tests plus all earlier `forge` lessons as regression checks.
- **CPU only.** All seven lessons run on CPU with standard Python, NumPy, and PyTorch 2.15.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference implementation of that lesson's pieces and continue. The lesson then shows as adopted, not solved.
