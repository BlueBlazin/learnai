## The idea

Compiling a graph down to WGSL shaders is only half of making GPU execution fast. If the runtime allocates a fresh GPU buffer for every intermediate tensor, recompiles shaders on every call, or flushes the GPU queue between kernels, launch and driver overhead erase the gains from operator fusion.

`ArenaRuntime` eliminates all three overheads with four cooperating pieces:

1. **Structural WGSL pipeline caching (`get_pipeline`).** Because `forge` passes tensor shapes, strides, and arena offsets through `var<uniform> params`, structurally identical kernels (such as repeated Transformer layers or two `Linear + bias + SiLU` layers of different widths) generate the exact same WGSL source string. Keying `self._pipeline_cache` by WGSL source avoids redundant shader compilation through `naga` and the GPU backend compiler.
2. **Single static activation arena and single read-only weights buffer (`compile_plan`).** `compute_liveness` and `plan_arena(..., align=256)` place all non-overlapping intermediate activations into one `GPUBuffer` (`arena_buf`), while immutable weights are padded to 256-byte boundaries and uploaded once into a separate read-only `GPUBuffer` (`weights_buf`). Keeping weights separate from the `read_write` arena avoids WebGPU's `STORAGE_READ_ONLY` vs `STORAGE_READ_WRITE` aliasing error on a single buffer (`docs/research/compilers-and-kernels-technical.md` section 4.2, Test A). Passing `weights_buf` and `arena_buf` into `compile_plan` lets dynamic-shape specializations reuse existing GPU memory with zero new allocations.
3. **256-byte-strided uniform table and single-pass dispatch (`run`).** Every kernel's uniform payload sits at `idx * uniform_stride` (a multiple of WebGPU's 256-byte `min-uniform-buffer-offset-alignment`) inside one `uniform_buf`. At runtime, `run` uploads only non-weight inputs, chains every `(pipeline, bind_group, workgroups)` inside one `GPUComputePassEncoder` (relying on WebGPU's automatic inter-dispatch memory barriers, Test C), submits once, and reads back only graph outputs via `resolve_buffer_root`.
4. **Batched GPU-synced timing (`benchmark`).** Because `queue.submit` is asynchronous, timing a single submit measures CPU encoding time, not GPU work. `benchmark` runs `warmup` full calls, submits `n_iters` back-to-back graph executions inside one compute pass, forces completion with a small `read_buffer` fence, and divides elapsed milliseconds by `n_iters`.

## Reference solution (Python)

`ArenaRuntime.get_pipeline` performs a dictionary lookup in `self._pipeline_cache`, compiling and incrementing `self.stats.pipelines_compiled` only on a miss.

`ArenaRuntime.compile_plan` plans liveness and arena offsets, packs 256-byte-aligned weights once (or reuses `weights_buf`), allocates `arena_buf` only when absent or undersized, compiles and caches each kernel's WGSL pipeline, packs all uniform structs at a 256-byte-aligned `uniform_stride`, creates one 3-binding bind group per kernel, updates `arena_bytes`/`naive_bytes`, and returns `CompiledGraph`.

`ArenaRuntime.run` validates and uploads non-weight inputs, dispatches all kernels in one compute pass, increments `dispatches` and `runs`, and reads back outputs at each output's buffer root (converting `bool` tensors via `arr_f32 != 0.0`). `ArenaRuntime.benchmark` warms up, encodes `n_iters` full passes in one command buffer, syncs with `read_buffer`, and returns `(out, elapsed_ms)`.

## Common mistakes

- **Skipping the pipeline cache** (`no_pipeline_cache`): recompiles identical WGSL strings on every `get_pipeline` call, inflating `pipelines_compiled` and driver compile latency.
- **Packing uniforms with 16-byte stride instead of 256-byte alignment** (`wrong_uniform_stride`): violates WebGPU's `min-uniform-buffer-offset-alignment` (256 bytes) as soon as a graph has two or more kernels.
- **Ignoring a reusable `arena_buf`** (`always_realloc_arena`): allocates a fresh workspace buffer on every `compile_plan` call even when the caller supplies an arena that is already large enough.
- **Opening a separate compute pass per kernel** (`separate_compute_passes`): fragments command encoding and adds per-pass submission overhead instead of chaining dispatches inside one `GPUComputePassEncoder`.
- **Returning raw `float32` for `bool` outputs** (`wrong_bool_readback`): leaves comparison outputs as `float32` (`0.0`/`1.0`) instead of converting them back to NumPy `bool`.
- **Ignoring `iters` in `benchmark`** (`benchmark_ignores_iters`): dispatches only 1 iteration inside the timed compute pass instead of `max(1, iters)`, misreporting latency and failing to amortize submit overhead.

## Complexity

For a plan with $K$ kernels, $W$ weight bytes, and arena size $A$:

- Compile time: $O(K)$ uniform packing and bind-group creation plus shader compilation only for the $U \le K$ distinct WGSL strings not already in `_pipeline_cache`.
- GPU memory: $O(A + W + 256 K)$ across exactly three buffers (`arena_buf`, `weights_buf`, `uniform_buf`), with $0$ dynamic GPU allocations per `run`.
- Runtime CPU overhead: $O(K)$ pass-encoder calls in a single `queue.submit`, plus host transfers only for non-weight inputs and graph outputs.

## In the wild

In PyTorch 2.15, TorchInductor's `CUDAGraphTreeManager` (`torch/_inductor/cudagraph_trees.py`) applies the same two principles on CUDA GPUs: it captures a whole sequence of fused kernel launches into one replayable command graph to eliminate per-kernel host launch overhead, and manages a static memory pool that reuses workspace addresses across non-overlapping activation lifetimes. On WebGPU (`wgpu` 0.33.0), live validation tests (`docs/research/compilers-and-kernels-technical.md` section 4.2) confirm that a single `var<storage, read_write>` arena plus a separate `var<storage, read>` weights buffer avoids per-dispatch `STORAGE_READ_ONLY` vs `STORAGE_READ_WRITE` conflicts while WebGPU automatically inserts memory barriers between consecutive dispatches in one compute pass.

**The same.** Both `forge`'s `ArenaRuntime` and TorchInductor's CUDA graph runtime pre-plan static activation memory, cache compiled kernels, and submit an entire graph's dispatches without host synchronization between operators.

**Different.** `CUDAGraphTreeManager` records branching execution trees directly in the CUDA driver so even the CPU loop over dispatches disappears at replay time, whereas WebGPU compute passes re-encode the lightweight command list on the CPU each call (still inside a single compute pass and single `queue.submit`).
