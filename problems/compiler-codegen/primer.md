In this module you complete `forge.py` by lowering fused, memory-planned `KernelPlan` graphs into executable WebGPU (`WGSL`) compute shaders, running them on a single static GPU workspace arena, wrapping the full compiler behind a `torch.compile`-style decorator with symbolic guards, and compiling a real PyTorch Transformer block end to end:

```python
import forge

# 1. Lower a fused graph to WGSL shaders and run on a single static GPU arena
plan = forge.build_fused_plan(graph)
runtime = forge.ArenaRuntime()
compiled = runtime.compile_plan(plan, weights=weights)
outputs = runtime.run(compiled, inputs)

# 2. Wrap any PyTorch nn.Module with symbolic shape guards and pipeline caching
compiled_block = forge.compile(transformer_block)
y = compiled_block(x)
```

## 1. Affine index lowering and `ModularIndexing`

Zero-copy views (`permute`, `slice`, `expand`, compatible `reshape`) never materialize intermediate buffers in `forge`. Instead, each operand arrives at a fused kernel as a `(root_buffer, ViewDescriptor)` pair. Inside a 1-D GPU thread loop with linear index `idx`, the compiler converts `idx` into a flat storage offset using TorchInductor's `ModularIndexing` decomposition:

- Align broadcast operands onto the kernel's iteration shape with stride-0 axes (`lower_broadcast_view`).
- Coalesce adjacent contiguous axes and collapse contiguous views directly to `idx` or `(offset + idx)`.
- Drop size-1 and stride-0 axes, then extract each remaining coordinate $c_d = (\text{idx} / \text{tail}_d) \bmod \text{shape}_d$ (omitting division when $\text{tail}_d = 1$ and modulo on the outermost axis) and sum $c_d \cdot \text{stride}_d$.

To keep compiled WGSL shaders reusable across dynamic tensor shapes, `forge` passes view offsets, divisors, moduli, and strides inside uniform parameters while specializing only the structural layout mode (`scalar`, `contiguous`, or `strided`).

## 2. The single-arena WebGPU binding contract

WebGPU (`wgpu` 0.33.0) enforces two hardware and validation constraints that shape every `forge` shader:

1. **No mixed read and read-write aliases on one buffer.** Binding two disjoint 256-byte-aligned slices of a single `GPUBuffer` as `var<storage, read>` and `var<storage, read_write>` in the same compute dispatch fails WebGPU validation (`STORAGE_READ_WRITE` is exclusive per buffer within a dispatch).
2. **Portable limits and uniform alignment.** The WebGPU portable minimum allows at most 8 storage buffers per shader stage, and WGSL's `uniform` address space rejects `array<u32, N>` because its 4-byte element stride is not a multiple of 16 bytes.

`forge` solves both with one fixed 3-binding layout across every generated compute shader:

| binding | WGSL declaration | role |
|---|---|---|
| `@group(0) @binding(0)` | `var<storage, read_write> arena: array<f32>` | single static activation workspace planned by `plan_arena` |
| `@group(0) @binding(1)` | `var<storage, read> weights: array<f32>` | immutable model parameters uploaded once |
| `@group(0) @binding(2)` | `var<uniform> params: Params` | flat `u32` fields padded to a multiple of 4 words (16 bytes) |

Every kernel reads inputs and writes outputs by indexing `arena` or `weights` with `u32` element offsets (`byte_offset // 4`) unpacked from `params`. WebGPU inserts automatic memory barriers between consecutive dispatches inside one `GPUComputePassEncoder`, so an entire compiled graph chains in a single pass with zero host readbacks between kernels.

## 3. WGSL codegen: elementwise, reductions, and tiled matmul

Each `FusedKernel.kind` lowers to one specialized WGSL template over the shared 3-binding layout:

- **Elementwise and copy kernels (`emit_elementwise_wgsl`).** One 1-D thread per output element (`@workgroup_size(256)`), evaluating the entire fused DAG of unary, binary, comparison, `where`, and constant nodes in registers and writing all kernel outputs directly to `arena`.
- **Fused reductions (`emit_reduction_wgsl`).** One 64-thread workgroup per output row (`@workgroup_size(64)`). Threads stride across arbitrary reduction lengths running fused prologues, combine partial values in `var<workgroup> sdata` via sequential-addressing tree reduction with uniform `workgroupBarrier()`, apply scalar epilogues, and stream fused full-row epilogues (such as RMSNorm scaling or Softmax division) in the same pass.
- **Tiled matmul with fused epilogue (`emit_matmul_wgsl`).** A `16x16` shared-memory tiled GEMM (`tile_a`, `tile_b` in `var<workgroup>`) with zero-padded out-of-bounds loads and uniform `workgroupBarrier()`. Batched 3-D and 4-D matmuls map batch and head slices onto `workgroup_id.z`, read transposed or strided inputs directly via strides in `params`, and run fused epilogues (bias, scale, `silu`, residual add) on each thread's register accumulator `acc` before storing.

## 4. Arena runtime, symbolic guards, and the Transformer capstone

The final three lessons assemble the full compiler stack:

- **`ArenaRuntime`** allocates one static activation arena and one read-only weights buffer, caches compiled `GPUComputePipeline` objects by WGSL source string, and dispatches every kernel of a `CompiledGraph` inside one compute pass.
- **`forge.compile`** traces a PyTorch `nn.Module` via `from_fx`, records `ShapeEnv` symbolic guards (`s == 0`, `s == 1`, or `s >= 2`), runs optimization, fusion, and arena compilation, and dispatches cached plans across varying dynamic batch or sequence sizes while recompiling only when a guard fails.
- **Transformer capstone (`forge-capstone-transformer`)** compiles a pre-norm GQA + SwiGLU Transformer block end to end, verifying float32 accuracy against PyTorch 2.15 alongside GPU dispatch reduction, static arena memory savings, dynamic-shape cache hits, and GPU speedup over eager execution.

## 5. The lessons

| order | lesson | what you build |
|---|---|---|
| 1 | `forge-index-lowering` | `lower_broadcast_view`, `lower_index_expr`, and `eval_index_expr` |
| 2 | `forge-wgsl-elementwise` | `_wgsl_op_expr`, `emit_elementwise_wgsl`, `pack_elementwise_params`, and `run_wgsl_kernel` |
| 3 | `forge-wgsl-reduction` | `_partition_reduction_kernel`, `emit_reduction_wgsl`, and `pack_reduction_params` |
| 4 | `forge-wgsl-matmul` | `_extract_matmul_and_epilogue`, `emit_matmul_wgsl`, and `pack_matmul_params` |
| 5 | `forge-arena-runtime` | `ArenaRuntime.get_pipeline`, `compile_plan`, `run`, and `benchmark` |
| 6 | `forge-torch-compile` | `optimize_graph`, `CompiledModule._compile_for_inputs`, `__call__`, and `compile` |
| 7 | `forge-capstone-transformer` | `build_eager_plan`, `build_transformer_block`, and `compile_and_benchmark` |

## 6. How the lessons work

- **One growing file.** Every lesson continues your `forge.py` from `fusion-and-memory`. Submitting a lesson runs its own cases plus all earlier `forge` lessons as regression checks.
- **CPU and WebGPU.** Lesson 1 (`forge-index-lowering`) runs on CPU. Lessons 2 through 7 execute live WGSL compute shaders via `wgpu` (`requires = "webgpu"`) alongside CPU tests for WGSL emission and uniform parameter packing.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference implementation of that lesson's pieces and continue. The lesson then shows as adopted, not solved.
