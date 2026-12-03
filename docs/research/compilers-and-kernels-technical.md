# ML Compilers and GPU Kernels: Technical Research

Date: 2026-12-03.
Environment checked: Python 3.15.2, PyTorch 2.15.0, `wgpu` 0.33.0, NumPy 2.5.4 on Apple M1 Max (Metal backend).
Scope: Grounding reference for the independent `compilers-and-kernels` curriculum track (zero coupling to `dyad` or `nabla`).

Evidence convention: Every verified claim carries a `[VERIFIED]` tag with its primary source URL, local installed source file and line range, or live test output run on this machine today.

---

## 1. PyTorch 2.15 `torch.fx`, `ShapeEnv`, AOTAutograd, and TorchInductor

### 1.1 Live `torch.fx.symbolic_trace` Verification on PyTorch 2.15.0

`[VERIFIED]` Live execution in PyTorch 2.15.0 (`/tmp/learnai-compilers-spike/test_fx_and_pytorch.py`) traced four modules: `RMSNorm`, `SwiGLUMLP`, `PreNormGQABlock` (pre-norm Transformer block with RMSNorm, GQA KV repeat via unsqueeze/expand/reshape, `torch.matmul` and `@`, `F.softmax`, `permute`, `contiguous`, residual adds, and slicing `x[:, :-1, :]`), and `TransposeVariants` (`x.transpose(1, 2)` vs `torch.transpose(a, 1, 2)`).

#### Node Opcode Taxonomy (`node.op`) and `node.target` Types

| `node.op` | `type(node.target)` | Example from Live PyTorch 2.15.0 Trace | Notes for Compiler Frontends |
| :--- | :--- | :--- | :--- |
| `placeholder` | `str` | `target='x'`, `args=()` | Graph input; parameter name of `forward`. |
| `get_attr` | `str` | `target='weight'`, `target='norm1.weight'` | Dotted path into `GraphModule` parameters/buffers when custom submodules are traced through. |
| `call_module` | `str` | `target='w_gate'`, `target='mlp.w_gate'` | Only emitted for leaf modules (built-in `nn.Module` subclasses like `nn.Linear`). Custom `nn.Module` subclasses (`RMSNorm`, `SwiGLUMLP`) are traced through recursively by default. |
| `call_method` | `str` | `target='pow'`, `'mean'`, `'view'`, `'transpose'`, `'expand'`, `'reshape'`, `'permute'`, `'contiguous'` | `args[0]` is `self` (the receiver tensor node). |
| `call_function` | `builtin_function_or_method` or `function` | `operator.add`, `operator.mul`, `operator.matmul`, `operator.getitem`, `builtins.getattr`, `torch.rsqrt`, `torch.matmul`, `torch.transpose`, `F.silu`, `F.softmax` | Python operators lower to `operator.*`; `torch.*` C++ functions are `builtin_function_or_method`; `torch.nn.functional.*` Python wrappers are `function`. |
| `output` | `str` (`'output'`) | Single return: `args=(mul_1,)`; Tuple return: `args=((transpose_1, reshape),)` | Always 1-element `args` tuple wrapping the actual return value (so a tuple return is nested inside `args[0]`). |

#### Critical FX Lowering Gotchas Observed Live in PyTorch 2.15.0

1. **`torch.matmul` vs `@` (`operator.matmul`) emit different targets:**
   `[VERIFIED]` `torch.matmul(q, k.transpose(-2, -1))` traced to `call_function` with `target=<built-in method matmul of type object ...>` (`torch.matmul`), whereas `attn @ v` traced to `call_function` with `target=<built-in function matmul>` (`operator.matmul`). A frontend importer must map both `torch.matmul` and `operator.matmul` to the same matmul IR op.
2. **`tensor.transpose` vs `torch.transpose` emit different opcodes:**
   `[VERIFIED]` `x.transpose(1, 2)` traced to `op='call_method', target='transpose'`, whereas `torch.transpose(a, 1, 2)` traced to `op='call_function', target=torch.transpose`. The same split applies to `reshape`, `view`, `mean`, `pow`, and `sum`.
3. **`operator.getitem` is overloaded for shape unpacking AND tensor slicing/unsqueeze:**
   `[VERIFIED]` In `PreNormGQABlock`:
   - `B, T, C = h.shape` emitted `call_function getattr(mul_1, 'shape')` followed by three `call_function operator.getitem(getattr_1, 0/1/2)` nodes whose outputs fed directly into `view(q_proj, getitem, getitem_1, 4, 16)`.
   - `k[:, :, None, :, :]` emitted `call_function operator.getitem(transpose_1, (slice(None), slice(None), None, slice(None), slice(None)))`.
   - `x[:, :-1, :]` emitted `call_function operator.getitem(add_3, (slice(None), slice(None, -1, None), slice(None)))`.
   A compiler importer must distinguish `getitem` on a `getattr(..., 'shape')` tuple (static or symbolic dim extraction) from `getitem` on a tensor (slice / unsqueeze).
4. **`torch.nn.functional` defaults and private kwargs leak into `node.kwargs`:**
   `[VERIFIED]` `F.silu(x)` traced with `kwargs={'inplace': False}`. `F.softmax(scores, dim=-1)` traced with `kwargs={'dim': -1, '_stacklevel': 3, 'dtype': None}`. Importers must ignore private kwargs such as `_stacklevel` and handle default `dtype=None` / `inplace=False`.
5. **Leaf module boundary (`nn.Linear`) vs traced-through custom modules:**
   `[VERIFIED]` `nn.Linear` remained `call_module` (`target='q_proj'`, `'mlp.w_gate'`), requiring the importer to inspect `traced.get_submodule(node.target)` for `.weight` and `.bias`. Meanwhile `RMSNorm` and `SwiGLUMLP` were inlined automatically, emitting `get_attr` nodes (`'norm1.weight'`, `'norm2.weight'`).

### 1.2 Core ATen and PrimTorch Decomposition Philosophy

`[VERIFIED]` Local PyTorch 2.15.0 source (`torch/_decomp/__init__.py` L305-334 and `torch/_prims/__init__.py`).
- **Two-tier opset reduction:** PyTorch exposes over 2,000 ATen operators. Writing lowering, fusion, and autograd rules for all 2,000 is infeasible.
- **Core ATen opset:** `torch._decomp.core_aten_decompositions()` returns `955` operator decompositions in PyTorch 2.15.0 (`[VERIFIED]` live call: `len(core_aten_decompositions()) == 955`), reducing high-level ops (such as `addcmul`, `baddbmm`, `silu`, `layer_norm`) into a canonical ~250-op Core ATen set post-autograd, excluding decompositions that emit `prim` ops (`torch/_decomp/__init__.py` L311-316).
- **PrimTorch (`torch._prims`):** Further lowers Core ATen into a minimal primitive opset with explicit type promotion and explicit broadcasting (`broadcast_in_dim`, `convert_element_type`), isolating backend codegen from PyTorch's implicit broadcasting and dtype promotion rules.

### 1.3 PyTorch `ShapeEnv` Symbolic Shape Guards (`s == 0` and `s == 1`)

`[VERIFIED]` Local PyTorch 2.15.0 source (`torch/fx/experimental/symbolic_shapes.py` L5913-6014) and live test:

```python
# torch/fx/experimental/symbolic_shapes.py L5947-5951, L5993-5998
if val in (0, 1) and specialize_zero_one:
    if val == 0:
        return sympy.S.Zero
    else:
        return sympy.S.One
...
if positive:
    self._add_assertion(sympy_expr > 1)
    self.var_to_range[sympy_expr] = self._default_value_range(do_not_specialize_zero_one)
```

Live verification in PyTorch 2.15.0 (`ShapeEnv` with `DimDynamic.DYNAMIC`):
- `val = 1` -> returns concrete Python `int` `1` (specializes `s == 1`).
- `val = 0` -> returns concrete Python `int` `0` (specializes `s == 0`).
- `val = 8` -> returns `torch.SymInt` (`s36`) with value range `VR[2, int_oo]` and an implicit guard `s >= 2`.

**Why `0/1` specialization exists:**
- **`s == 1` (broadcast specialization):** A dimension of size 1 can broadcast against any size `N`, has an unused stride (effectively stride 0 during broadcast), and collapses out of contiguity checks. Guarding `s == 1` vs `s >= 2` lets generated kernels hardcode whether an axis broadcasts without runtime branches inside inner loops.
- **`s == 0` (empty-tensor specialization):** Zero-sized tensors skip reductions, divisions by `numel`, and kernel launches entirely. Guarding `s >= 2` guarantees non-empty extents so generated loops and divisors are provably positive.

### 1.4 AOTAutograd Min-Cut Joint Forward/Backward Partitioner

`[VERIFIED]` Local PyTorch 2.15.0 source (`torch/_functorch/partitioners.py`, `min_cut_rematerialization_partition` L4176, `get_node_weight` L2662-2703, flow-graph construction L2745-2828, diagnostics L3002-3007).

AOTAutograd traces a **joint forward + backward FX graph** and partitions it into a forward graph and a backward graph by solving a minimum s-t cut on a directed `networkx.DiGraph` where every FX node `X` is split into two vertices `X_in` and `X_out`:

| Flow Graph Edge | Capacity | Meaning in Partition |
| :--- | :--- | :--- |
| `source -> X_in` | `math.inf` | `X` is **banned from recomputation** (compute-heavy / unfusible ops like `mm`, `bmm`, `conv`, RNG ops, collectives, or nodes required in forward). Must stay on the forward (`source`) side. |
| `X_in -> X_out` | `weight` from `get_node_weight(X)` | **Cost of saving `X`'s output** from forward to backward. Cutting this edge means `X` is computed in forward and its tensor is saved for backward. |
| `X_out -> Y_in` | `math.inf` | **Data dependency** (`Y` consumes `X`). Cannot be cut; forces any node depending on a backward-only node to stay in backward. |
| `X_in -> sink` | `math.inf` | `X` is in `tangents_closure` (depends on loss grad, must run in backward) or marked `must_recompute`. |
| `X_out -> sink` | `math.inf` | `X`'s output is needed by backward (not in `tangents_closure`, e.g., forward input consumed by backward). |

**How `get_node_weight` assigns save capacities (`partitioners.py` L2662-2703):**
1. Static-lifetime inputs (model parameters when `treat_parameters_as_free_to_save=True`): `weight = 0` (free to save, already resident in memory).
2. View ops when `config.recompute_views=True`: `weight = math.inf` (never save a view; always recompute the view metadata cheaply in backward).
3. Non-tensor outputs (except `BackwardState` / `FakeScriptObject` / opaque nodes which get `0.0`) or `SymFloat`: `math.inf` / `INT_INF`.
4. Standard activation tensors: base byte size `_size_of(node)` scaled by a proximity bias `int(mem_sz * (1.1 ** max(min(node.dist_from_bw, 100), 1)))`, doubled (`mem_sz * 2`) if the node is not already materialized (e.g., fusible intermediate).

**Net effect:** Cheap fusible pointwise ops (`silu`, `rsqrt`, `exp`, elementwise ops) have finite `X_in -> X_out` save cost and NO `source -> X_in` ban edge, so if their input is smaller (or already saved), the min-cut cuts *before* them and places `X` on the `sink` side (recomputed inside fused backward kernels). Expensive ops (`mm`, `conv`) have `source -> X_in = inf`, so they are never recomputed; either their output or a smaller downstream tensor is saved.

### 1.5 TorchInductor `Scheduler` Fusion Legality and `ModularIndexing`

`[VERIFIED]` Local PyTorch 2.15.0 source (`torch/_inductor/scheduler.py`, `torch/utils/_sympy/functions.py`, `torch/_inductor/ir.py`, `torch/_inductor/index_propagation.py`).

#### Scheduler Fusion Legality (`torch/_inductor/scheduler.py`)
- **`Scheduler.can_fuse(node1, node2, ...)` (L10376-10422):**
  1. Wraps speculative loop transformations (reordering, reindexing) in `_LoopMutationTracker`, rolling back all mutations if fusion is rejected.
  2. Calls `_can_fuse_impl` / `_can_fuse` (L10465-10520): verifies device placement compatibility, reduction pair contracts (`can_fuse_reduction_pair`), strict reduction ordering preservation, template/epilogue fusion eligibility, and excludes `GroupedSchedulerNode`, non-template `NopKernelSchedulerNode`, and non-Triton `ExternKernelSchedulerNode`.
  3. **Cycle check (`will_fusion_create_cycle`, L8979-9014):** Runs DFS over fused-node ancestors (`node.ancestors`) to check whether merging `node1` and `node2` creates an indirect path between them through another node outside the fused pair. If so, fusion is rejected.
  4. **Peak memory check (`_can_fuse_peak_memory_check`):** Rejects fusions that would regress peak live memory past policy limits.
- **Mix-order reduction fusion (`MixOrderReduction.can_fuse`, L456-510):** Allows fusing sibling reductions (non-ancestor/descendant) that share common read buffers across contiguous vs strided reduction orders when total elements `>= 5 * 2**20` (avoiding overhead when workloads fit in L2).

#### `ModularIndexing` Index Lowering
- **`ModularIndexing(a, b, c)` (`torch/utils/_sympy/functions.py` L329-375):** Represents `(a // b) % c` (integer floor division then C modulus for provably non-negative indices).
  - Evaluates to `0` when `base == 0` or `modulus == 1`.
  - Cancels common factors via `safe_gcd(base, divisor)`.
  - Drops additive terms in `base` divisible by `modulus * divisor` (when all terms are provably non-negative).
- **View/Reshape lowering (`torch/_inductor/ir.py` L4185-4195):** When a fused kernel flattens a multi-dimensional iteration space into a single linear index `var` and reads a reshaped/viewed tensor, Inductor decomposes `var` into per-axis coordinates by stacking `ModularIndexing(var, divisor, modulus)` expressions.
- **Compile-time range simplification (`torch/_inductor/index_propagation.py` L210-240):** `IndexPropagation` attaches `ValueRanges(0, upper_bound(v) - 1)` for every loop variable to `ShapeEnv`, enabling SymPy simplifications that fold redundant modulo/division operations out of inner loops.

---

## 2. OpenXLA Fusion Legality and Static Memory Planning

### 2.1 XLA `InstructionFusion` Cycle-Detection Rule

`[VERIFIED]` OpenXLA primary source: `xla/service/instruction_fusion.h`, `xla/service/instruction_fusion.cc`, and `xla/service/hlo_reachability_map.h` (https://github.com/openxla/xla/blob/main/xla/service/instruction_fusion.h).

In a dataflow DAG (HLO computation), merging two nodes `P` (producer) and `C` (consumer) into a single fused node `F` is **illegal** if there exists any directed path:

```text
P -> ... -> X -> ... -> C    (path length >= 2, where X is NOT in the fused cluster F)
```

**Why:** Replacing `{P, C}` with a single atomic execution node `F` turns `P -> ... -> X` into `F -> ... -> X` and `X -> ... -> C` into `X -> ... -> F`, creating a cycle `F -> ... -> X -> ... -> F`. Neither `F` nor `X` can execute first because each depends on the other's output.

**How OpenXLA enforces this:**
- Maintains an `HloReachabilityMap` (bitset transitive closure over topological order) for O(1)/fast reachability queries between any two HLO instructions.
- Uses `CanFuseOnAllPaths(producer, consumer, reachability, cache)` to verify whether every path from `producer` to `consumer` stays within fusible/included nodes, memoizing intermediate queries to avoid exponential blowup on diamond subgraphs.
- **Multi-output fusion (MOF) vs producer duplication:**
  - If `P` feeds both `X` (unfusible, e.g., a matmul) and `C` (fusible), and `X` also feeds `C` (a diamond `P -> X -> C` and `P -> C`), fusing `P` into `C` without including `X` creates a cycle. The compiler must either **not fuse**, or **duplicate** `P` (cloning cheap elementwise producers so `C` gets a private copy `P'` with no outgoing edge to `X`).
  - For sibling nodes `A` and `B` sharing an input `P` with no path between `A` and `B` (`!reachable(A, B)` and `!reachable(B, A)`), multi-output fusion can legally fuse `A` and `B` into one kernel that reads `P` once and emits two outputs.

### 2.2 Static Memory Planning (`HeapSimulator` & `GlobalDecreasingSizeBestFitHeap`)

`[VERIFIED]` OpenXLA primary source: `xla/service/heap_simulator/heap_simulator.h` and `heap_simulator.cc` (https://github.com/openxla/xla/blob/main/xla/service/heap_simulator/heap_simulator.h).

Rather than calling `malloc`/`free` dynamically at runtime, a static ML compiler pre-computes byte offsets inside a single pre-allocated **arena buffer** for every intermediate tensor:

1. **Liveness Analysis with View Aliasing:**
   - Schedule all IR ops in a valid topological execution order `t = 0, 1, ..., T-1`.
   - Each non-view buffer `b` has a birth step `def[b]` and a death step `last_use[b] = max(step(u) for u in users(b))`.
   - **View aliasing rule:** Zero-copy view ops (`view`, `reshape`, `slice`, `transpose`, `broadcast`) do not allocate new storage; they point to their root base buffer `root(v)`. Therefore, every read of view `v` extends the live interval of `root(v)`:
     `last_use[root(v)] = max(last_use[root(v)], last_use[v])`.
   - Graph inputs stay live across `[0, last_use]` (or live-in from `-1`), and graph outputs stay live through `T` so their slots are never overwritten before execution finishes.
2. **Greedy-by-Size-Descending Interval Offset Allocator (`GlobalDecreasingSizeBestFitHeap`):**
   - Collect all live intervals `(def[b], last_use[b], aligned_size[b])`, where `aligned_size[b] = ceil(bytes[b] / align) * align` (e.g., `align = 256` bytes for WebGPU/CUDA/Metal).
   - Sort buffers by **descending `aligned_size`** (tie-breaking by longer lifetime or lower `def`).
   - For each buffer `b`, find all already-placed buffers `b'` whose live intervals overlap `b`: `def[b] <= last_use[b'] and def[b'] <= last_use[b]`.
   - Query the occupied byte ranges `[offset[b'], offset[b'] + aligned_size[b'])` of those overlapping buffers (OpenXLA accelerates this with a `BufferIntervalTree`), compute the free gaps between them, and assign `b` the **best-fit** (smallest gap `>= aligned_size[b]`, or lowest free offset) aligned to `align`.
   - **Why descending size beats chronological allocation:** Placing the largest tensors first locks down the floor of the arena cleanly; small temporary tensors pack into the gaps between large lifetimes instead of fragmenting the arena into unusable holes.

### 2.3 Rematerialization Under a Memory Budget

1. **Chen et al. (2016), "Training Deep Nets with Sublinear Memory Cost"** (`[VERIFIED]` https://arxiv.org/abs/1604.06174):
   - Partitioning an `n`-layer sequential graph into `sqrt(n)` segments and checkpointing only segment boundaries reduces peak activation memory from `O(n)` to `O(sqrt(n))`, at the cost of recomputing each segment once during backward (roughly one extra forward pass total). Recursive checkpointing reaches `O(log n)` memory at `O(n log n)` compute.
2. **Jain et al. (2020), "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization" (MLSys 2020)** (`[VERIFIED]` https://arxiv.org/abs/1910.02653):
   - Generalizes checkpointing to arbitrary DAGs (skip connections, branches, non-uniform compute/memory costs) under an explicit peak memory budget `M`.
   - Formulates scheduling as a Mixed-Integer Linear Program (MILP) with binary variables `R_{t,i}` (compute node `i` at stage `t`) and `S_{t,i}` (retain node `i` in memory entering stage `t`), minimizing total compute cost `sum_{t,i} C_i * R_{t,i}` subject to dependency availability (`R_{t,j} <= S_{t,i} + R_{t,i}` for edges `i -> j`) and peak live memory `<= M` at every stage.

---

## 3. GPU Execution Model and Memory Hierarchy (Hardware Rules)

These exact hardware rules govern deterministic static cost analyzers and kernel optimization exercises.

### 3.1 Reference GPU Hardware Profiles

`[VERIFIED]` NVIDIA Ampere A100 (CC 8.0) and Hopper H100 (CC 9.0) architectural specs (NVIDIA CUDA C++ Programming Guide / Whitepapers):

| Hardware Parameter | NVIDIA A100 (SM_80) | NVIDIA H100 (SM_90) | Notes for Cost Models |
| :--- | :--- | :--- | :--- |
| Warp size | 32 threads | 32 threads | Fixed SIMT execution width across NVIDIA architectures. |
| Max warps / SM | 64 | 64 | Occupancy denominator (`active_warps / 64`). |
| Max threads / SM | 2,048 | 2,048 | `64 warps * 32 threads`. |
| Max threads / block | 1,024 | 1,024 | Hard launch-config bound. |
| 32-bit registers / SM | 65,536 (64K) | 65,536 (64K) | Shared across all active threads on an SM. |
| Max registers / thread | 255 | 255 | Exceeding forces spills to local memory (DRAM/L1). |
| Max shared memory / SM | 164 KB | 228 KB | Configurable L1/SMEM split. |
| Shared memory banks | 32 banks x 4 bytes | 32 banks x 4 bytes | Bank width = 4 bytes (32-bit word). |
| Global L1 line / L2 sector | 128 B / 32 B | 128 B / 32 B | 4 sectors per L1 cache line. |
| Peak HBM bandwidth | ~1.55 - 2.0 TB/s (HBM2e) | ~3.0 - 3.35 TB/s (HBM3 SXM) | Model-dependent (PCIe vs SXM). |
| Peak FP32 / TF32 Tensor | 19.5 / 156 TFLOP/s (dense) | 67 / 495-500 TFLOP/s (dense) | Sparse Tensor Core specs are 2x dense. |

### 3.2 Global Memory Coalescing Rules

`[VERIFIED]` NVIDIA CUDA memory hierarchy documentation (128-byte L1 cache lines, 32-byte L2 sectors):

When a 32-thread warp executes a load/store of `elem_bytes` per active thread at byte addresses `[a_0, ..., a_31]`:
- **L1 cache-line transactions (128 B):**
  `n_lines = len({b // 128 for a in addrs for b in (a, a + elem_bytes - 1)})`
- **L2 sector transactions (32 B):**
  `n_sectors = len({b // 32 for a in addrs for b in (a, a + elem_bytes - 1)})`
- **Bandwidth efficiency:** `(active_threads * elem_bytes) / (n_sectors * 32)` (sector-level) or `/ (n_lines * 128)` (cache-line-level).

Deterministic cases for 32 active threads loading 4-byte `f32` (128 useful bytes):

| Access Pattern (`a_t` in bytes) | 128 B Lines | 32 B Sectors | Sector Efficiency |
| :--- | :---: | :---: | :---: |
| Unit stride, aligned: `4 * t` | 1 | 4 | 100.0% |
| Unit stride, misaligned +4 B: `4 * t + 4` | 2 | 5 | 80.0% |
| Stride-2: `8 * t` | 2 | 8 | 50.0% |
| Stride-4: `16 * t` | 4 | 16 | 25.0% |
| Stride-32 (column of 32-col row-major matrix): `128 * t` | 32 | 32 | 12.5% (3.1% per 128 B line) |

### 3.3 Shared Memory Bank Conflicts, `+1` Padding, and CUTLASS/CuTe XOR Swizzle

`[VERIFIED]` NVIDIA CUDA Shared Memory specification and CUTLASS / CuTe `Swizzle<B, M, S>` documentation:

1. **Bank mapping:** 32 banks, 4-byte (32-bit word) stride:
   `word_addr = byte_addr // 4`
   `bank = word_addr % 32`
2. **Broadcast / multicast exception:** Multiple threads in a warp reading the **exact same `word_addr`** hit the same bank but are served simultaneously in 1 cycle (**0 conflict**).
3. **N-way bank conflict count:** For a 32-thread warp with active accesses `{word_addr_t}`:
   `ways = max(len({w for w in words if w % 32 == b}) for b in range(32))`
   - `ways == 1`: conflict-free (1 shared-memory replay).
   - `ways == N`: N-way bank conflict (N serialized transactions).
4. **`+1` Padding Trick (32x32 transpose):**
   - Naive `tile[32][32]` (`f32`): row access `(r, t)` hits `bank = (32*r + t) % 32 = t` (1-way); column access `(t, c)` hits `bank = (32*t + c) % 32 = c` (**32-way conflict**!).
   - Padded `tile[32][33]` (`f32`): column access `(t, c)` hits `bank = (33*t + c) % 32 = (t + c) % 32`, hitting 32 distinct banks (**1-way, conflict-free**) at a 3.1% memory cost.
5. **CUTLASS / CuTe XOR Swizzle `Swizzle<B, M, S>`:**
   - Parameterized by `B` (`BBits`: width of XOR bitfield), `M` (`MBase`: low-order bits kept unchanged to preserve vector alignment), and `S` (`SShift`: bit shift separating source and target bitfields).
   - Mathematical map on linear offset `off`:
     `swizzle(off) = off ^ ((off & (((1 << B) - 1) << (M + S))) >> S)`
   - **32x32 `f32` matrix example (`Swizzle<5, 0, 5>` on word index, or `Swizzle<5, 2, 5>` on byte offset):**
     `col_phys = col ^ row`.
     - Row access (fixed `row`, `col in 0..31`): `col ^ row` is a bijection on `0..31` -> **1-way (0 conflicts)**.
     - Column access (fixed `col`, `row in 0..31`): `col ^ row` is a bijection on `0..31` -> **1-way (0 conflicts)**.
     - **Zero padding bytes wasted** (unlike `+1` padding, preserves power-of-two array sizes and 16-byte vector alignment when `M=4`, e.g., CUTLASS SW128 `Swizzle<3, 4, 3>` for 128-byte rows with 16-byte `vec4`/TMA atoms).

### 3.4 Occupancy Bounds and the Roofline Model

`[VERIFIED]` Williams, Waterman, Patterson (2009) Roofline paper and NVIDIA SM occupancy model:

- **Occupancy bounds** for a kernel with `threads_per_block` (`T`), `regs_per_thread` (`R`), and `smem_per_block` (`S`):
  - `warps_per_block = ceil(T / 32)`
  - `blocks_by_warps = max_warps_per_sm // warps_per_block`
  - `blocks_by_regs = regs_per_sm // (warps_per_block * 32 * R)` (with hardware register allocation granularity per warp)
  - `blocks_by_smem = smem_per_sm // S` (if `S > 0`, else `max_blocks_per_sm`)
  - `active_blocks = min(max_blocks_per_sm, blocks_by_warps, blocks_by_regs, blocks_by_smem)`
  - `occupancy = (active_blocks * warps_per_block) / max_warps_per_sm`
- **Roofline model:**
  - Arithmetic Intensity: `AI = Total_FLOPs / Total_HBM_Bytes` (FLOP/byte).
  - Ridge Point: `AI_ridge = Peak_FLOPs_per_sec / Peak_Bandwidth_bytes_per_sec`.
  - Attainable Performance: `Perf <= min(Peak_FLOPs_per_sec, AI * Peak_Bandwidth_bytes_per_sec)`.
  - Example: On H100 SXM (TF32 dense ~495 TFLOP/s, HBM3 ~3.35 TB/s), `AI_ridge ≈ 148 FLOP/byte` (and `~295 FLOP/byte` for FP16/BF16 Tensor Core ~989 TFLOP/s). Elementwise ops (`AI < 1`) and LayerNorm/Softmax (`AI ~ 1-4`) are deeply memory-bound; large GEMMs (`AI = 2*M*N*K / (bytes*(M*K + K*N + M*N))`) cross the ridge point and become compute-bound.

### 3.5 Parallel Tree Reduction and Blelloch Prefix Sum

`[VERIFIED]` Mark Harris, "Optimizing Parallel Reduction in CUDA" and GPU Gems 3 Chapter 39 ("Parallel Prefix Sum (Scan) with CUDA"):

- **Tree reduction (Interleaved vs Sequential Addressing):**
  - *Interleaved addressing (v1)*: `if (tid % (2*s) == 0) sdata[tid] += sdata[tid + s]` causes severe warp divergence (half the threads in every active warp sit idle) and modulo overhead.
  - *Interleaved strided (v2)*: `idx = 2*s*tid; if (idx < blockDim) sdata[idx] += sdata[idx + s]` removes divergence inside active warps, but `2*s*tid` strides by powers of 2 and causes 2-way, 4-way, ..., 16-way shared memory bank conflicts.
  - *Sequential addressing (v3)*: `for (s = blockDim/2; s > 0; s >>= 1) { if (tid < s) sdata[tid] += sdata[tid + s]; barrier(); }` eliminates bank conflicts completely (threads `0..31` access consecutive words `0..31` and `s..s+31`) and keeps warps fully active until `s < 32`. Adding two global elements during the initial load into `sdata` halves the grid size so no workgroup starts half-idle.
- **Blelloch work-efficient parallel prefix sum (exclusive scan):**
  - Total work `O(n)` (`2*(n-1)` adds), parallel depth `O(log n)`:
    1. **Up-sweep (reduce):** for `d = n/2, n/4, ..., 1` (`offset` doubles `1, 2, 4, ...`), active threads add `temp[ai] + temp[bi]` into `temp[bi]`.
    2. **Clear root:** thread 0 sets `temp[n - 1] = 0`.
    3. **Down-sweep:** for `d = 1, 2, ..., n/2` (`offset` halves), active threads swap `(temp[ai], temp[bi]) <- (temp[bi], temp[ai] + temp[bi])`.
  - **Bank-conflict-free offset macro (32 banks, `LOG_NUM_BANKS = 5`):**
    `CONFLICT_FREE_OFFSET(idx) = (idx >> 5)` (or `(idx >> 5) + (idx >> 10)` for multi-level conflict elimination), indexing shared memory at `idx + CONFLICT_FREE_OFFSET(idx)`. Without this macro, power-of-two strides `2*offset` hit bank 0 simultaneously across up to 32 threads.

---

## 4. WebGPU / WGSL via `wgpu` 0.33.0 (Live Spike on Apple M1 Max)

All tests in this section were executed live on this machine (`Apple M1 Max`, `IntegratedGPU`, `Metal` backend, `wgpu 0.33.0`, scripts in `/tmp/learnai-compilers-spike/`).

### 4.1 Device and Portable Limits

`[VERIFIED]` Live `wgpu` 0.33.0 query (`test_wgpu_arena_and_quirks.py`):

| Limit Key (`wgpu` 0.33.0 hyphenated keys) | Apple M1 Max Default Device | WebGPU Spec Portable Minimum | Design Implication |
| :--- | :---: | :---: | :--- |
| `max-storage-buffers-per-shader-stage` | `31` | **`8`** | Keep kernels <= 8 storage bindings (single arena uses 1-2!). |
| `min-storage-buffer-offset-alignment` | `256` B | `256` B | Sub-buffer bindings MUST align byte offsets to 256 B. |
| `min-uniform-buffer-offset-alignment` | `256` B | `256` B | Dynamic uniform offsets MUST align to 256 B. |
| `max-compute-workgroup-storage-size` | `32,768` B (32 KB) | `16,384` B (16 KB) | Keep `var<workgroup>` tiles <= 16 KB for portability (<= 32 KB on M1 Max). |
| `max-compute-invocations-per-workgroup` | `1,024` | `256` | Workgroups of `16x16 = 256` are universally portable. |
| `max-compute-workgroup-size-x / y / z` | `1024 / 1024 / 1024` | `256 / 256 / 64` | Safe portable default: `(16, 16, 1)` or `(256, 1, 1)`. |
| `max-buffer-size` | `41,747,087,360` B (~38.9 GB) | `268,435,456` B (256 MB) | Single arena easily holds all activations on M1 Max. |
| `max-storage-buffer-binding-size` | `4,294,967,292` B (~4 GB) | `134,217,728` B (128 MB) | Note `wgpu` 0.33.0 uses hyphenated limit keys (`max-buffer-size`), NOT snake_case. |

### 4.2 CRITICAL Finding: Static Arena Single-Buffer Binding Rules

`[VERIFIED]` Live `wgpu` 0.33.0 validation tests (`test_wgpu_arena_and_quirks.py`) + WebGPU specification (https://www.w3.org/TR/webgpu/):

| Test Case | Setup | Live Result on `wgpu 0.33.0` |
| :--- | :--- | :--- |
| **Test A** | Single `GPUBuffer`, two disjoint 256 B-aligned slices `[0..256)` and `[256..512)` bound as `binding(0): var<storage, read>` and `binding(1): var<storage, read_write>` in ONE dispatch | **FAIL (`GPUValidationError`)**: `Attempted to use Buffer with '' label with conflicting usages. Current usage BufferUses(STORAGE_READ_ONLY) and new usage BufferUses(STORAGE_READ_WRITE). BufferUses(STORAGE_READ_WRITE) is an exclusive usage and cannot be used with any other usages within the usage scope (renderpass or compute dispatch).` |
| **Test B** | Single `GPUBuffer`, two disjoint 256 B-aligned slices `[0..256)` and `[256..512)` BOTH bound as `var<storage, read_write>` in ONE dispatch | **PASS**: Produced exact output `[3, 6, 9, ..., 48]`. Legal in WebGPU because both bindings share the same `STORAGE_READ_WRITE` usage. |
| **Test C** | Single `GPUBuffer` bound ONCE as `var<storage, read_write> arena: array<f32>` + `var<uniform> params` carrying element offsets (`in_off`, `out_off`, `n`), **two chained dispatches** in ONE compute pass | **PASS**: Dispatch 1 (`* 5.0`) -> Dispatch 2 (`* 2.0`) produced exact `[10, 20, ..., 160]`. Confirms WebGPU inserts automatic memory barriers between consecutive dispatches within a single compute pass. |
| **Test D** | Single `GPUBuffer` bound `read` in Dispatch 1 (writing to another buffer) and `read_write` in Dispatch 2 within ONE compute pass | **PASS**: Confirms WebGPU's usage conflict scope for compute passes is **per-dispatch**, not per-compute-pass. |

**Architectural Decision for `forge-arena-runtime`:**
- **Do NOT** try to bind disjoint slices of a single arena `GPUBuffer` as mixed `read` and `read_write` (Test A hard-fails validation in WebGPU/wgpu).
- **Recommended architecture (Test C + separate read-only weights buffer):**
  1. Allocate **one** `var<storage, read_write> arena: array<f32>` `GPUBuffer` for all intermediate activations (planned by the static decreasing-size best-fit allocator) and pass per-dispatch tensor element offsets via a 16-byte-aligned `var<uniform>` struct.
  2. Keep immutable model weights in a **separate** `var<storage, read>` `GPUBuffer` (or per-weight read-only buffers).
  3. Advantages: uses only **1-2 storage buffer bindings** regardless of how many fused inputs/outputs a kernel has (never hits the portable 8-storage-buffer limit), avoids 256-byte binding-offset fragmentation for small tensors, allows chaining an entire compiled graph inside a single `GPUComputePassEncoder` with automatic inter-dispatch synchronization, and cleanly avoids all `STORAGE_READ_ONLY` vs `STORAGE_READ_WRITE` conflict errors.
  4. (Pattern B, multiple `read_write` sub-bindings at 256 B aligned offsets, also works when a kernel has <= 8 tensors and wants separate typed arrays `a[i]`, `b[i]`, `out[i]` without manual offset indexing, as long as ALL arena bindings in the shader are declared `var<storage, read_write>`.)

### 4.3 Live GEMM, Reduction, and FlashAttention Benchmarks on Apple M1 Max

`[VERIFIED]` Live execution in `wgpu` 0.33.0 (`test_wgpu_kernels.py`), timed over 10-20 back-to-back dispatches synced via `map_sync`, compared against PyTorch 2.15.0 `float32`:

#### Matrix Multiplication (`C = A @ B`, `float32`)

| Matrix Shape | WGSL Kernel | Mean Time (ms) | Throughput (GFLOP/s) | Speedup vs Naive | Max Abs Error vs `torch.matmul` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `512 x 512 x 512` | Naive (`16x16` WG, global loads) | `1.896` | `141.6` | `1.00x` | `0.00e+00` |
| `512 x 512 x 512` | Tiled `16x16` (`var<workgroup>`) | `1.528` | `175.6` | `1.24x` | `0.00e+00` |
| `512 x 512 x 512` | 2D RegBlock `4x4` + `vec4<f32>` (`64x64x16` tile) | `0.385` | `697.0` | **`4.92x`** | `0.00e+00` |
| `1024 x 1024 x 1024` | Naive (`16x16` WG, global loads) | `11.624` | `184.7` | `1.00x` | `0.00e+00` |
| `1024 x 1024 x 1024` | Tiled `16x16` (`var<workgroup>`) | `6.826` | `314.6` | `1.70x` | `0.00e+00` |
| `1024 x 1024 x 1024` | 2D RegBlock `4x4` + `vec4<f32>` (`64x64x16` tile) | `1.302` | **`1,649.7`** | **`8.93x`** (`5.24x` vs tiled) | `0.00e+00` |

*(Sanity check on `256x256` with unit-variance random inputs: `ref_max = 69.764`, `out_max = 69.764`, `max_abs_err = 0.00e+00` because both WGSL `fma` and ARM64 Accelerate `fmla` accumulate `k = 0..K-1` in IEEE float32.)*

#### Shared-Memory Tree Reduction and Causal FlashAttention

- **Sequential-addressing tree reduction** (`N = 65,536`, 128 workgroups of 256 threads, first-add-on-load, `workgroupBarrier()`):
  `gpu_sum = -497.205811`, `torch_sum = -497.205750`, `abs_err = 6.10e-05` (`[VERIFIED]` live run).
- **Online Softmax + Causal FlashAttention tile loop** (`S = 128`, `D = 32`, `Br = 16`, `Bc = 16`, causal tile skipping `j < wid.x + 1`, `var<workgroup>` tiles for `sK` and `sV`, register-resident `q_reg` and `o_acc`):
  `max_abs_err = 1.19e-07` against `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)` (`[VERIFIED]` live run).

### 4.4 Verified WGSL / `naga` / Metal Quirks

1. **`exp(f32)` overflow behavior (`[VERIFIED]` Test E):** On Metal, `exp(88.7228) = 3.4026977e38` (finite), `exp(89.0) = inf`, `exp(-89.0) = 0.0`, `exp(-1e9) = 0.0`. Max-subtraction is mandatory in softmax/cross-entropy, and masked entries must use `-3.402823e38` (or explicit `select(0.0, exp(...), valid)`) rather than computing `exp(-inf - (-inf)) = exp(nan)` when an entire tile is masked.
2. **Uniform address space 16-byte array stride rule (`[VERIFIED]` Test F):** `naga` rejects `array<u32, 4>` inside `var<uniform>` with:
   `Alignment requirements for address space Uniform are not met ... The array stride 4 is not a multiple of the required alignment 16`.
   *Fix:* Use flat scalar struct fields (`a: u32, b: u32, c: u32, d: u32`) or `array<vec4<u32>, N>` in uniform structs, and pad total struct size to a multiple of 16 bytes when nesting or using dynamic offsets.
3. **Uniform control flow for `workgroupBarrier()`:** WGSL static uniformity analysis rejects `workgroupBarrier()` placed inside a branch conditioned on non-uniform values (such as `if (row < M) { ... workgroupBarrier(); }`). Bounds checks must use `select(...)` or guard only the load/store inside the loop while keeping all threads executing the barrier uniformly (as demonstrated in the verified tiled GEMM and FlashAttention shaders above).
4. **No `var<storage, read>` + `var<storage, read_write>` aliasing on the same `GPUBuffer`:** Enforced per-dispatch by `wgpu-core` even on disjoint 256 B slices (Section 4.2 Test A).
5. **Portable 8 storage buffer limit:** Although `wgpu 0.33.0` on Apple M1 Max exposes 31 storage buffers per stage, WebGPU portable defaults cap it at 8. Single-arena design guarantees every kernel stays well below 8.

---

## 5. Triton 3.x Kernels (`tl.dot`, L2 Swizzling, FlashAttention-2, Fused Cross-Entropy)

### 5.1 Audit of Existing `python/src/learnai/kit/tritonshim.py`

`[VERIFIED]` Direct read of `python/src/learnai/kit/tritonshim.py` (1,143 lines).

**Already implemented in `tritonshim.py`:**
- Execution model: `@tl.jit`, `tl.launch`, `kernel[grid](...)`, 1D-3D grids, `tl.program_id`, `tl.num_programs`, `tl.cdiv`, `tl.next_power_of_2`, `tl.constexpr`, `tl.static_range`.
- Safety diagnostics: `OutOfBounds` on unmasked out-of-range load/store, poison values (`NaN` / max int) on masked loads without `other=`, `DataRace` detection when two programs write the same element, fixed-seed random program execution order, AST source validator (`_check_source`), and `Counters` (`programs`, `loads`, `stores`, `elements_loaded`, `elements_stored`).
- Ops in `LANGUAGE` (L867-871): `arange`, `full`, `zeros`, `zeros_like`, `cast` / `.to()`, `where`, `sum`, `max`, `min`, `maximum`, `minimum`, `clamp`, `abs`, `sqrt`, `rsqrt`, `exp`, `log`, `sigmoid`, `load`, `store`, `.T`, axis expansion (`x[:, None]`, `x[None, :]`), Triton dtype promotion rules (kind -> width -> unsigned), C-style integer `//` and `%`.
- CUDA passthrough: `compile_with_triton` swaps `tritonshim` globals for `triton.language` when CUDA tensors are passed.

**NOT implemented in `tritonshim.py` (L67 & L867-871):**
- **`tl.dot`** (missing from `LANGUAGE`; calling `tl.dot(...)` is rejected by `_check_source`).
- Atomics (`tl.atomic_add`, `tl.atomic_max`, etc.).
- Block pointers / tensor descriptors (`tl.make_block_ptr`, `tl.advance`).
- `tl.trans`, `tl.permute`, `tl.reshape`, `tl.broadcast_to`, `tl.exp2`, `tl.log2`, `tl.math.*`, `tl.argmax`, `tl.cumsum`, `tl.associative_scan`.
- `bfloat16` dtype, `@triton.autotune`, `num_warps` / `num_stages` launch kwargs.

*Curriculum note:* Any Triton matmul or FlashAttention exercise running on CPU via `tritonshim` will need `tl.dot` (with strict 2D/3D shape, power-of-two, `>= 16` minimum-size, and `acc` / `input_precision` validation matching real Triton) added either to `tritonshim` or a dedicated kernel runner.

### 5.2 `tl.dot` Specification and Constraints

`[VERIFIED]` Official Triton documentation (`triton.language.dot`, https://triton-lang.org/main/python-api/generated/triton.language.dot.html) and Triton compiler semantic checks:

```python
tl.dot(input, other, acc=None, input_precision=None, allow_tf32=None, max_num_imprecise_acc=None, out_dtype=tl.float32)
```

- **Shapes:** Accepts 2D blocks `(M, K)` and `(K, N)` -> `(M, N)`, or 3D batched blocks `(B, M, K)` and `(B, K, N)` -> `(B, M, N)`.
- **Hardware-enforced minimum block sizes:** On real Triton, all matrix dimensions (`M`, `N`, `K`) must be **powers of two** and **`>= 16`** (`lhs.shape[-2] >= 16 and lhs.shape[-1] >= 16 and rhs.shape[-1] >= 16`, raising `AssertionError: All values in both first input shape ... and second input shape ... must be >= 16!`) because `tl.dot` lowers directly to GPU Tensor Core `mma` instructions. Matrix-vector products must use elementwise multiply + `tl.sum` rather than `tl.dot`.
- **Precision and accumulation:**
  - `acc`: Optional accumulator block (`D = A @ B + acc`). Typical mixed-precision pattern: load `fp16`/`bf16` tiles, initialize `acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)`, accumulate `acc = tl.dot(a, b, acc)`.
  - `input_precision`: Controls FP32 Tensor Core lowering (`"tf32"`, `"tf32x3"`, `"ieee"`). On Ampere/Hopper GPUs, default FP32 uses TF32; specify `input_precision="ieee"` for exact IEEE 754 FP32 (3-8x slower).
  - `allow_tf32`: Deprecated legacy boolean flag; do not pass both `allow_tf32` and `input_precision`.

### 5.3 Triton Matmul L2 Cache PID Swizzling (`GROUP_SIZE_M`)

`[VERIFIED]` Official Triton Matrix Multiplication tutorial (`03-matrix-multiplication.py`, https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html):

Naive row-major PID mapping causes consecutive SMs to stream across all `N` columns of `B` before reusing any tile of `B`, thrashing the L2 cache. Grouped (super-grouped) ordering traverses vertical stripes of `GROUP_SIZE_M` row blocks across columns so concurrent programs share both `A` rows and `B` columns in L2:

```python
pid = tl.program_id(axis=0)
num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

**Important subtlety verified in Triton's source:** `pid_m` MUST compute `(pid % num_pid_in_group) % group_size_m` rather than `pid % group_size_m`. For the final trailing group where `group_size_m < GROUP_SIZE_M`, `num_pid_in_group` is not necessarily a multiple of `group_size_m`; omitting the inner `% num_pid_in_group` shifts `pid_m` out of phase with `pid_n` and causes duplicate/missed output tiles.

### 5.4 FlashAttention-2 Online Softmax Loop and Causal Tile Skipping

`[VERIFIED]` Tri Dao (2023), "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (arXiv:2307.08691, Algorithm 1):

- **Loop structure:** Parallelize outer loop over `(batch, head, query_block i)` across thread blocks; inner loop iterates over key/value blocks `j` loaded into on-chip SRAM.
- **Per-tile online softmax update** (maintaining running row-max `m_i`, denominator `l_i`, and unnormalized output accumulator `O_i` in registers):
  1. Compute tile scores `S_ij = Q_i @ K_j^T * scale` (shape `Br x Bc`).
  2. Apply causal mask (`S_ij = -inf` where `col > row`) **only on diagonal boundary tiles**.
  3. Update running max: `m_new = max(m_i, rowmax(S_ij))`.
  4. Rescale factor: `alpha = exp(m_i - m_new)`.
  5. Local unnormalized weights: `P_ij = exp(S_ij - m_new)`.
  6. Update denominator and unnormalized output:
     `l_i = alpha * l_i + rowsum(P_ij)`
     `O_i = diag(alpha) @ O_i + P_ij @ V_j`
     `m_i = m_new`
  7. **Deferred epilogue rescale (FlashAttention-2 improvement over v1):** Divide `O_i = diag(1 / l_i) @ O_i` **once** after the `j` loop finishes, and store `L_i = m_i + log(l_i)` (logsumexp) for O(N) backward recomputation.
- **Causal tile skipping:**
  - **Strictly upper-triangular blocks** (`j_start > i_end`): skipped completely (no `K_j`/`V_j` load, no `tl.dot`, no softmax). Eliminates ~50% of total FLOPs and HBM traffic, yielding `~1.7x-1.8x` speedup on long causal sequences.
  - **Strictly lower-triangular blocks** (`j_end <= i_start`): zero masking overhead; loop runs at full Tensor Core throughput.
  - **Diagonal boundary blocks**: explicit `col <= row` mask applied in SRAM before `rowmax` and `exp`.

### 5.5 Liger-Kernel / Unsloth Fused Chunked Cross-Entropy (Forward + In-Place Backward)

`[VERIFIED]` Liger-Kernel paper & source (`linkedin/Liger-Kernel`, arXiv:2410.10989, FusedLinearCrossEntropy):

Materializing the full `[B * T, V]` logit matrix from `lm_head` dominates LLM training VRAM (e.g., `B * T = 4096, V = 128,256` in `fp32` is `2.10 GB` for logits alone, plus `2.10 GB` for `dLogits`). Fused chunked linear cross-entropy eliminates this materialization:

- **Inputs:** Hidden states `H` of shape `(N, D)` (where `N = B * T`), classifier weights `W` of shape `(V, D)`, targets `y` of shape `(N,)` with `N_valid` non-ignored tokens (`y_t != ignore_index`).
- **Chunk loop over sequence chunks `H_c` of size `(C, D)`** (with inner vocabulary tiling of size `V_c` inside the Triton cross-entropy kernel via online log-sum-exp):
  1. **Chunked projection:** `X_c = H_c @ W^T` (shape `(C, V)`, small enough to stay transient).
  2. **Online Log-Sum-Exp & Loss (in Triton over vocab tiles):**
     For each token `t` in the chunk, stream over `V` in tiles to compute exact `LSE_t = log(sum_{v=0}^{V-1} exp(x_{t, v}))` using online max-stabilized accumulation.
     Per-token loss: `L_t = -x_{t, y_t} + LSE_t` (0 if `y_t == ignore_index`).
  3. **In-place logit gradient (overwriting `X_c` in place during the forward pass):**
     For each token `t` and vocab index `v`:
     `dX_{t, v} = (exp(x_{t, v} - LSE_t) - I(v == y_t)) / N_valid` (or `0` if `y_t == ignore_index`).
     Scaling by `1 / N_valid` (exact global non-ignored token count) guarantees mathematically identical gradients to PyTorch's `reduction="mean"` cross-entropy.
  4. **Immediate chunked backward matmuls (while `dX_c` is hot, then discard `dX_c`):**
     - `dH_c = dX_c @ W` (stored into output `dH[c_start:c_end]`).
     - `dW += dX_c^T @ H_c` (accumulated across chunks into `dW`).
- **Memory savings:** Peak activation memory drops from `O(N * V)` to `O(C * V)` (typically `80%+` memory reduction for large-vocabulary LLMs) with zero mathematical approximation.
