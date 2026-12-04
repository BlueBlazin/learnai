## The idea

Compiling a real Transformer block ties together every subsystem of `forge` and lets you measure the concrete impact of compiler optimizations against an honest unfused baseline on the same GPU:

1. **Fair eager baseline (`build_eager_plan`).** Running `_materialize_view_outputs(fold_views(graph))` keeps zero-copy views zero-copy while placing every compute or copy node (`elementwise`, `reduction`, `matmul`, `contiguous`) in its own 1-node `FusedKernel`. On `PreNormGQABlock`, this produces `58` GPU dispatches.
2. **Seeded Transformer block (`build_transformer_block`).** `PreNormGQABlock` combines every operator family `forge` supports: `RMSNorm` (prologue + `sum` reduction + epilogue), QK-norm, GQA key/value repetition (`unsqueeze`/`expand`/`reshape`), batched 4-D strided `Q @ K^T` with fused scale and sliced causal mask, `F.softmax` (multi-pass reduction with `amax` and `sum`), `attn @ V`, `SwiGLUMLP` (`matmul + bias + silu` and residual adds).
3. **End-to-end compilation and measurement (`compile_and_benchmark`).** Compiling `module` via `forge.compile(module)` exercises the full pipeline: `from_fx` -> `optimize_graph` -> `ShapeEnv` symbolic guards -> `build_fused_plan` (`58 -> 17` dispatches, `3.41x` fewer) -> `compute_liveness` + `plan_arena` (`68.7%` peak memory savings) -> WGSL codegen -> `ArenaRuntime` single-arena single-pass execution. Reusing `compiled_mod` on `x_dynamic` (a longer sequence `T2 >= 2`) verifies that `ShapeEnv` guards hit with `0` new shader compilations and `compiles_after_dynamic == 1`. Benchmarking `eager_compiled` vs `fused_compiled` via `ArenaRuntime.benchmark` measures real GPU-synced latency on WebGPU.

## Reference solution (Python)

`build_eager_plan` folds views, materializes view outputs, emits one `{name}` cluster per compute/copy node in topological order, and returns `_plan_from_clusters(g, clusters, kinds)`.

`build_transformer_block` calls `torch.manual_seed(seed)`, instantiates `PreNormGQABlock`, calls `.eval()`, and returns it.

`compile_and_benchmark` evaluates `module(x)` in PyTorch under `torch.no_grad()`, compiles and runs `compiled_mod = compile(module)`, constructs and compiles the eager op-by-op baseline on the same `wgpu` device, benchmarks both via `ArenaRuntime.benchmark`, executes `compiled_mod(x_dynamic)` (defaulting to doubled sequence length `t * 2` seeded with `999`), and returns `CapstoneReport` with all accuracy, dispatch, memory, guard, and speedup metrics.

## Common mistakes

- **Fusing inside `build_eager_plan`** (`eager_plan_fuses_ops`): delegating to `build_fused_plan` produces `17` dispatches instead of `58`, collapsing `dispatch_reduction` to `1.0x` and erasing the benchmark contrast.
- **Omitting `_materialize_view_outputs` in `build_eager_plan`** (`eager_plan_skips_view_materialize`): drops view-only graph outputs such as a final `permute`, leaving zero kernels when a copy is required.
- **Forgetting `torch.manual_seed(seed)` in `build_transformer_block`** (`block_ignores_seed`): produces non-deterministic weights across repeated calls with the same seed.
- **Timing `eager_compiled` for `fused_ms`** (`benchmarks_eager_as_fused`): measures unfused execution twice, driving `speedup` down to `~1.0x`.
- **Using batch size `1` for default `x_dynamic`** (`dynamic_uses_batch_one`): violates the `x_0 >= 2` guard recorded on `B >= 2`, triggering a guard failure (`compiles_after_dynamic == 2`) instead of a dynamic cache hit.
- **Reporting `arena_bytes / naive_bytes` as `arena_savings`** (`wrong_arena_savings_formula`): reports the retained fraction (`~0.31`) instead of the saved fraction `1.0 - arena_bytes / naive_bytes` (`~0.69`).

## Complexity

On `PreNormGQABlock` (`dim=128, n_heads=4, n_kv_heads=2, hidden_dim=384, B=2, T=64 -> 96`, measured on Apple M1 Max with `wgpu` 0.33.0):

- Dispatches: `58` eager -> `17` fused (`3.41x` reduction), backed by only `12` unique compiled WGSL pipelines.
- Static activation arena: `524,288` bytes (`512 KiB`) vs `1,673,216` bytes (`1.60 MiB`) naive (`68.67%` savings).
- Accuracy vs PyTorch 2.15 `float32`: `max_abs_err = 4.77e-7`, `dynamic_max_abs_err = 4.77e-7`.
- GPU latency: `eager_ms ~ 1.45 ms` -> `fused_ms ~ 0.67 ms` (`~2.18x` speedup; `~2.36x` at `dim=64, T=32`).

## In the wild

The full pipeline you built across `forge`'s 22 lessons corresponds directly to the four stages of PyTorch 2.15's `torch.compile` and OpenXLA:

- **Capture and guards:** TorchDynamo (`torch/_dynamo/guards.py`: `GuardBuilder`, `CheckFunctionManager`) + `ShapeEnv` (`torch/fx/experimental/symbolic_shapes.py` `0`/`1` specialization).
- **Joint partitioning and fusion legality:** AOTAutograd (`torch/_functorch/partitioners.py`: `min_cut_rematerialization_partition`), OpenXLA `HloReachabilityMap` (`xla/hlo/analysis/hlo_reachability.h`) and `InstructionFusion` (`xla/service/instruction_fusion.h`), and TorchInductor's `Scheduler.can_fuse` (`torch/_inductor/scheduler.py`).
- **Static memory planning:** OpenXLA's `GlobalDecreasingSizeBestFitHeap` (`xla/service/heap_simulator/heap_simulator.h`) and TorchInductor's `CUDAGraphTreeManager` (`torch/_inductor/cudagraph_trees.py`).
- **Codegen:** TorchInductor's `ModularIndexing` (`torch/utils/_sympy/functions.py`) and `TritonScheduling` / `TritonKernel` (`torch/_inductor/codegen/triton.py`).

**The same.** Every core compiler invariant is identical: SSA graph IR with view stride folding, `0`/`1` symbolic guards, cycle-free producer-consumer and epilogue fusion, decreasing-size best-fit static arena planning, and single-pass GPU execution with structural kernel caching.

**Different.** Production stacks emit hardware-specific Triton/PTX/Metal kernels with Tensor Core `mma`, FlashAttention tiling across the entire attention block, autotuned tile shapes, and C++ guard/CUDA-graph dispatch, whereas `forge` compiles portable WebGPU/WGSL shaders so the entire compiler fits in one readable Python library and runs live on any desktop GPU.
