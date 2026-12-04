In this final capstone lesson, you assemble every pass of `forge` to compile and benchmark a real PyTorch pre-norm Transformer block (`RMSNorm`, QK-norm, Grouped-Query Attention with causal masking, `SwiGLUMLP`, and residual connections) end to end on WebGPU, verifying float32 accuracy against PyTorch, kernel dispatch reduction, static arena memory savings, zero-recompile dynamic sequence lengths, and real GPU speedup over unfused eager execution.

## What is already in your file

Your file contains the complete `forge` compiler stack from lessons 1 through 21 (`from_fx`, `optimize_graph`, `fold_views`, `_materialize_view_outputs`, `_plan_from_clusters`, `VIEW_OPS`, `ELEMENTWISE_OPS`, `REDUCE_OPS`, `build_fused_plan`, `compute_liveness`, `plan_arena`, `ArenaRuntime`, `CompiledModule`, `compile`) plus four given definitions for this lesson:

- `RMSNorm(dim, eps=1e-5)`: PyTorch `nn.Module` computing `x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight`.
- `SwiGLUMLP(dim, hidden_dim)`: PyTorch `nn.Module` computing `w_down(F.silu(w_gate(x)) * w_up(x))`.
- `PreNormGQABlock(dim, n_heads, n_kv_heads, hidden_dim, max_seq_len=256)`: pre-norm Transformer block combining `norm1`, Q/K/V projections, `q_norm`/`k_norm`, GQA KV expansion (`unsqueeze`/`expand`/`reshape`), scaled `Q @ K^T` with sliced `causal_bias`, `F.softmax`, `attn @ V`, `o_proj`, residual adds, `norm2`, and `SwiGLUMLP`. Raises `ValueError` if `dim % n_heads != 0` or `n_heads % n_kv_heads != 0`.
- `CapstoneReport`: frozen dataclass with fields `max_abs_err`, `eager_dispatches`, `fused_dispatches`, `dispatch_reduction`, `arena_bytes`, `naive_bytes`, `arena_savings`, `eager_ms`, `fused_ms`, `speedup`, `pipelines_before_dynamic`, `pipelines_after_dynamic`, `compiles_after_dynamic`, and `dynamic_max_abs_err`.

Search the file for `# ---- Lesson 220: forge-capstone-transformer` to find your three stubs (`build_eager_plan`, `build_transformer_block`, and `compile_and_benchmark`).

## Mental model

A single `PreNormGQABlock` forward pass contains roughly 60 primitive operations across projections, normalizations, GQA head expansion, causal attention, SwiGLU gating, and residual connections. Compiling it through `forge` delivers four measurable wins simultaneously:

1. **Operator fusion (`build_fused_plan` vs `build_eager_plan`).** Unfused eager execution launches one GPU kernel per compute or copy node (`58` dispatches on `PreNormGQABlock`). Fusion folds bias adds, `silu`, scaling, causal masks, and residual adds into matmul epilogues and folds RMSNorm and Softmax prologues/epilogues into reduction kernels, cutting dispatch count to `17` (`3.41x` fewer dispatches) and eliminating dozens of global-memory round trips.
2. **Static arena reuse (`plan_arena`).** Liveness analysis with view aliasing allows `plan_arena` to pack non-overlapping intermediate activations into one static workspace, cutting peak activation memory by over `68%` compared with naive bump allocation.
3. **Dynamic shape guard hits (`forge.compile`).** Because `PreNormGQABlock` reads `T` via `x.shape` and slices `causal_bias.narrow(0, 0, T).narrow(1, 0, T)`, `from_fx` preserves symbolic shape metadata (`sym_shape`, `sym_stops`). Changing `T` from `32` to `48` (or `64` to `96`) satisfies the recorded `ShapeEnv` guards (`x_0 >= 2`, `x_1 >= 2`, `x_2 == dim`), reusing uploaded weights and compiling `0` new WGSL pipelines.
4. **GPU wall-clock speedup (`ArenaRuntime.benchmark`).** Measuring `iters` back-to-back GPU executions synced via readback isolates real GPU execution speed, showing that fused kernels outrun unfused eager WGSL on the same device.

> [!CHECK Why does `build_eager_plan` still run `_materialize_view_outputs(fold_views(graph))` and skip `VIEW_OPS` instead of emitting a separate dispatch for every `permute`, `slice`, or `expand` node?]
> Zero-copy views have no compute shader of their own in `forge`: they are folded into `ViewDescriptor` strides read by downstream kernels. Only a graph output that is itself a view needs a `contiguous` copy (`_materialize_view_outputs`). Skipping `VIEW_OPS` keeps the eager baseline fair by comparing unfused compute and copy dispatches (`1` op per kernel) against fused kernels on the exact same view-folded graph.

## Specification

```python
def build_eager_plan(graph: Graph) -> KernelPlan: ...

def build_transformer_block(
    dim: int = 64,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    hidden_dim: int = 192,
    max_seq_len: int = 256,
    seed: int = 0,
) -> nn.Module: ...

def compile_and_benchmark(
    module: nn.Module,
    x: torch.Tensor,
    *,
    x_dynamic: torch.Tensor | None = None,
    warmup: int = 3,
    iters: int = 10,
) -> CapstoneReport: ...
```

### `build_eager_plan(graph)`

- Fold views and materialize any view graph outputs via `g = _materialize_view_outputs(fold_views(graph))`.
- Iterate `g.topo_sort()`. Skip nodes whose `op` is `"input"`, `"const"`, or in `VIEW_OPS`.
- Create one single-node cluster `{name}` per remaining node, assigning its kernel kind:
  - `"elementwise"` if `nd.op in ELEMENTWISE_OPS`
  - `"reduction"` if `nd.op in REDUCE_OPS`
  - `"matmul"` if `nd.op == "matmul"`
  - `"contiguous"` otherwise
- Return `_plan_from_clusters(g, clusters, kinds)`.

### `build_transformer_block(dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192, max_seq_len=256, seed=0)`

- Seed PyTorch with `torch.manual_seed(seed)`.
- Construct `PreNormGQABlock(dim=dim, n_heads=n_heads, n_kv_heads=n_kv_heads, hidden_dim=hidden_dim, max_seq_len=max_seq_len)`, call `.eval()`, and return it.

### `compile_and_benchmark(module, x, *, x_dynamic=None, warmup=3, iters=10)`

- Compute `ref_out = module(x)` under `torch.no_grad()`.
- Wrap `module` with `compiled_mod = compile(module)`, execute `gpu_out = compiled_mod(x)`, and compute `max_abs_err = float((gpu_out - ref_out).abs().max().item())`.
- From `fused_compiled = compiled_mod.last_compiled`, read `fused_dispatches = len(fused_compiled.plan.kernels)`, `arena_bytes = fused_compiled.arena_plan.total_bytes`, `naive_bytes = fused_compiled.arena_plan.naive_bytes`, and `arena_savings = 1.0 - (arena_bytes / naive_bytes) if naive_bytes > 0 else 0.0`.
- Build the eager baseline on the same optimized graph: trace `raw_graph, weights = from_fx(module, x)`, run `opt_graph = optimize_graph(raw_graph)`, build `eager_plan = build_eager_plan(opt_graph)`, compile on `eager_runtime = ArenaRuntime(device=compiled_mod.runtime.device)` via `eager_compiled = eager_runtime.compile_plan(eager_plan, weights)`, and record `eager_dispatches = len(eager_compiled.plan.kernels)`.
- Build `np_in = {input_name: np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)}` for the single non-weight input `input_name` of `opt_graph`.
- Warm up both `eager_runtime` and `compiled_mod.runtime` before timing so GPU clocks stabilize equally for both paths, then time `eager_compiled` and `fused_compiled` for `iters` GPU iterations via `ArenaRuntime.benchmark` (for example, warming up both runtimes and taking medians over alternating `[eager, fused]` and `[fused, eager]` rounds so measurement is independent of timing order).
- Record `pipelines_before = compiled_mod.runtime.stats.pipelines_compiled`.
- If `x_dynamic is None`, seed `torch.manual_seed(999)` and create `x_dynamic = torch.randn(b, t * 2, c, dtype=torch.float32)` where `b, t, c = x.shape`.
- Compute `dyn_ref = module(x_dynamic)` under `torch.no_grad()`, run `dyn_gpu = compiled_mod(x_dynamic)`, compute `dyn_err = float((dyn_gpu - dyn_ref).abs().max().item())`, and record `pipelines_after = compiled_mod.runtime.stats.pipelines_compiled`.
- Return `CapstoneReport` with `dispatch_reduction = eager_dispatches / max(1, fused_dispatches)`, `speedup = eager_ms / max(1e-9, fused_ms)`, `compiles_after_dynamic = compiled_mod.stats.compiles`, and all measured fields above.

## Example

On `block = build_transformer_block(dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192, max_seq_len=128, seed=7)` with `torch.manual_seed(123)` inputs `x` of shape `(2, 32, 64)` and `x_dynamic` of shape `(2, 48, 64)` (`warmup=5, iters=20`):

- Accuracy: `max_abs_err = 4.77e-7`, `dynamic_max_abs_err = 4.77e-7` vs PyTorch 2.15 `float32`.
- Dispatches: `eager_dispatches = 58`, `fused_dispatches = 17` (`dispatch_reduction = 3.41x`).
- Arena memory: `arena_bytes = 131,072` vs `naive_bytes = 418,816` (`arena_savings = 68.70%`).
- Dynamic guard cache: `pipelines_before_dynamic = 12`, `pipelines_after_dynamic = 12` (`0` new shaders), `compiles_after_dynamic = 1`.
- GPU latency (Apple M1 Max, `wgpu` 0.33.0): `eager_ms ~ 1.10 ms`, `fused_ms ~ 0.47 ms` (`speedup ~ 2.36x`).

## Constraints

- `build_transformer_block` and `build_eager_plan` (single-op clusters, view-output materialization, numerical equivalence, and `>= 3.0x` dispatch reduction vs `build_fused_plan`) are tested on CPU (`requires="cpu"`). Live GPU execution and benchmarking run under `requires="webgpu"`.
- Float32 GPU accuracy must satisfy `max_abs_err < 1e-4` and `dynamic_max_abs_err < 1e-4` against PyTorch 2.15.
- Cost and speed thresholds on `PreNormGQABlock`: `dispatch_reduction >= 3.0`, `arena_savings >= 0.30`, `pipelines_after_dynamic == pipelines_before_dynamic`, `compiles_after_dynamic == 1`, and steady-state `fused_ms / eager_ms <= 1.30` (on dedicated local GPUs, fused execution typically reaches `~2x` speedup; the wider ceiling accommodates shared virtualized GPUs and software WebGPU adapters).

## Why this matters

Every layer of a production ML compiler exists for the four numbers in `CapstoneReport`: accuracy, dispatch reduction, peak workspace memory, and steady-state GPU latency. Together, the 22 lessons of `forge` mirror the full pipeline of `torch.compile`: FX graph capture, canonical optimization and view folding, symbolic guards, cycle-free operator fusion, static best-fit arena planning, GPU codegen, and single-pass execution.
