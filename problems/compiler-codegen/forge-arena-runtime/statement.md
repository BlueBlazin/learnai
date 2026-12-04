After this lesson, `forge` compiles any scheduled `KernelPlan` into a GPU-ready `CompiledGraph` backed by one static activation arena and one read-only weights buffer, caches compiled WebGPU pipelines by WGSL source, executes all kernels inside a single compute pass, and benchmarks GPU-synced latency.

## What is already in your file

Your file includes `GraphError`, `FusedKernel`, `KernelPlan`, `LiveInterval`, `ArenaPlan`, `resolve_buffer_root`, `compute_liveness`, `align_up`, `plan_arena`, `get_wgpu_device`, `_create_forge_layouts`, `emit_elementwise_wgsl`, `pack_elementwise_params`, `emit_reduction_wgsl`, `pack_reduction_params`, `emit_matmul_wgsl`, `pack_matmul_params`, and five given definitions for this lesson:

- `RuntimeStats`: dataclass with fields `dispatches`, `pipelines_compiled`, `arena_bytes`, `naive_bytes`, `arena_allocations`, and `runs` (all initialized to `0`).
- `CompiledGraph`: dataclass holding `plan`, `liveness`, `arena_plan`, `weight_offsets`, `weight_bytes`, `wgsl_sources`, `pipelines`, `workgroups`, `uniform_bytes`, `uniform_stride`, `arena_buf`, `weights_buf`, `uniform_buf`, and `bind_groups`.
- `_emit_kernel_wgsl(kernel)` and `_pack_kernel_params(kernel, arena_offsets, weight_offsets)`: dispatch codegen and uniform packing by `kernel.kind`.
- `ArenaRuntime.__init__(self, device=None)`: initializes `self.device` (calling `get_wgpu_device()` when `device is None`), creates the shared 3-binding layouts `self._bgl, self._pl = _create_forge_layouts(self.device)`, creates an empty `self._pipeline_cache: dict[str, Any]`, and creates `self.stats = RuntimeStats()`.

Search the file for `# ---- Lesson 200: forge-arena-runtime` to find your four stubs (`ArenaRuntime.get_pipeline`, `ArenaRuntime.compile_plan`, `ArenaRuntime.run`, and `ArenaRuntime.benchmark`).

## Mental model

A compiled ML runtime avoids two costly habits: allocating a fresh GPU buffer per intermediate tensor and recompiling identical shaders across layers or calls.

`ArenaRuntime` separates compile time (`compile_plan`) from steady-state execution (`run`) using three GPU buffers:

| buffer | WebGPU usage | lifetime | contents |
|---|---|---|---|
| `arena_buf` | `STORAGE \| COPY_SRC \| COPY_DST` | one static workspace per plan (reused if large enough) | runtime inputs, intermediates, and graph outputs at `plan_arena` byte offsets |
| `weights_buf` | `STORAGE \| COPY_DST` | uploaded once at compile time | immutable `is_weight` parameters, each padded to 256 bytes |
| `uniform_buf` | `UNIFORM \| COPY_DST` | uploaded once at compile time | kernel uniform structs packed at a 256-byte stride |

Every generated WGSL shader shares one 3-binding layout (`arena` at binding 0, `weights` at binding 1, `params` at binding 2), so structurally identical layers (such as two `Linear + bias + SiLU` layers of different widths) emit identical WGSL and reuse one cached `GPUComputePipeline`.

At runtime, `run` uploads non-weight inputs into `arena_buf`, dispatches every kernel inside one `GPUComputePassEncoder`, submits once, and reads back only graph outputs. WebGPU inserts barriers automatically between consecutive dispatches inside a compute pass, avoiding host round trips between kernels.

> [!CHECK Why can `compile_plan` pack all kernel uniform structs into a single `uniform_buf` with a 256-byte stride, yet cannot bind disjoint 256-byte slices of `arena_buf` as separate `read` and `read_write` storage bindings in one dispatch?]
> WebGPU's `min-uniform-buffer-offset-alignment` is 256 bytes, so each kernel's bind group can safely point binding 2 at `offset = idx * uniform_stride` inside one read-only `uniform_buf`. By contrast, `STORAGE_READ_WRITE` is an exclusive usage per `GPUBuffer` within a dispatch, so binding one slice of `arena_buf` as `read` and another slice of the same `arena_buf` as `read_write` fails validation. Binding `arena_buf` once as `read_write` (binding 0) and passing element offsets in `params` satisfies both rules.

## Specification

```python
class ArenaRuntime:
    def get_pipeline(self, wgsl: str) -> Any: ...

    def compile_plan(
        self,
        plan: KernelPlan,
        weights: dict[str, np.ndarray] | None = None,
        *,
        weights_buf: Any | None = None,
        weight_offsets: dict[str, int] | None = None,
        weight_bytes: int | None = None,
        arena_buf: Any | None = None,
    ) -> CompiledGraph: ...

    def run(
        self,
        compiled: CompiledGraph,
        inputs: dict[str, np.ndarray],
    ) -> list[np.ndarray]: ...

    def benchmark(
        self,
        compiled: CompiledGraph,
        inputs: dict[str, np.ndarray],
        *,
        warmup: int = 3,
        iters: int = 20,
    ) -> tuple[list[np.ndarray], float]: ...
```

### `ArenaRuntime.get_pipeline(self, wgsl)`

- If `wgsl` is in `self._pipeline_cache`, return the cached pipeline without compiling or changing `self.stats.pipelines_compiled`.
- On cache miss, call `self.device.create_shader_module(code=wgsl)` and `self.device.create_compute_pipeline(layout=self._pl, compute={"module": module, "entry_point": "main"})`.
- Store the pipeline in `self._pipeline_cache[wgsl]`, increment `self.stats.pipelines_compiled` by `1`, and return the pipeline.

### `ArenaRuntime.compile_plan(self, plan, weights=None, *, weights_buf=None, weight_offsets=None, weight_bytes=None, arena_buf=None)`

- Compute `liveness = compute_liveness(plan)` and `arena_plan = plan_arena(liveness, align=256)`.
- **Weights buffer.** If `weights_buf is None`:
  - Walk `plan.graph.inputs` in order, selecting nodes whose `attrs.get("is_weight", False)` is truthy.
  - Raise `GraphError` if any required weight name is missing from `weights` (treating `None` as `{}`).
  - Convert each weight to contiguous 1-D `float32`, align its byte size with `align_up(max(arr.nbytes, 4), 256)`, zero-pad to the aligned byte count, record its starting byte offset in `weight_offsets`, and concatenate all chunks.
  - Allocate one `GPUBuffer` of size `w_total = max(256, cursor)` with usage `wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST` and upload the concatenated buffer (or 64 zero `float32`s if there are no weights) via `self.device.queue.write_buffer`.
  - If `weights_buf is not None`, reuse `weights_buf`, `weight_offsets`, and `weight_bytes` directly without allocating or uploading weights.
- **Arena buffer.** Let `arena_needed = max(256, arena_plan.total_bytes)`. If `arena_buf is None` or `arena_buf.size < arena_needed`, allocate one `GPUBuffer` of size `arena_needed` with usage `wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST` and increment `self.stats.arena_allocations` by `1`. Otherwise reuse `arena_buf` without incrementing `self.stats.arena_allocations`.
- **Kernels and pipelines.** For each `kernel` in `plan.kernels`, call `_emit_kernel_wgsl(kernel)`, `self.get_pipeline(wgsl)`, and `_pack_kernel_params(kernel, arena_plan.offsets, weight_offsets)`.
- **Uniform buffer.** Let `uniform_stride = max(256, max((align_up(len(b), 256) for b in raw_params), default=256))`. Allocate a zero-initialized `bytearray` of size `max(256, uniform_stride * max(1, len(raw_params)))`, copy each `raw_params[idx]` at `idx * uniform_stride`, allocate one `GPUBuffer` with usage `wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST`, and upload the bytes.
- **Bind groups.** For each kernel index `idx`, create one bind group using `self._bgl`:
  - binding `0`: `arena_buf`, `offset=0`, `size=arena_buf.size`
  - binding `1`: `weights_buf`, `offset=0`, `size=weight_bytes`
  - binding `2`: `uniform_buf`, `offset=idx * uniform_stride`, `size=max(16, len(raw_params[idx]))`
- Set `self.stats.arena_bytes = arena_plan.total_bytes` and `self.stats.naive_bytes = arena_plan.naive_bytes`, then return `CompiledGraph(...)`.

### `ArenaRuntime.run(self, compiled, inputs)`

- For each non-weight input `inp` in `compiled.plan.graph.inputs`, raise `GraphError` if `inp not in inputs`, otherwise convert `inputs[inp]` to contiguous `float32` and upload it with `self.device.queue.write_buffer(compiled.arena_buf, compiled.arena_plan.offsets[inp], arr)`.
- Create one command encoder and one compute pass. For each `(pipeline, bind_group, wg)` in `zip(compiled.pipelines, compiled.bind_groups, compiled.workgroups)`, call `set_pipeline`, `set_bind_group(0, bind_group)`, and `dispatch_workgroups(*wg)`. End the compute pass and submit `[encoder.finish()]` once.
- Increment `self.stats.dispatches` by `len(compiled.pipelines)` and `self.stats.runs` by `1`.
- For each `out_name` in `compiled.plan.outputs`, resolve `root = resolve_buffer_root(graph, out_name)`, read `nd.type.numel * 4` bytes from `compiled.arena_buf` at `buffer_offset=compiled.arena_plan.offsets[root]`, reshape as `float32` to `nd.type.shape` (copying so the array owns its memory), and convert `bool` outputs via `arr_f32 != 0.0`. Return the list of output arrays.

### `ArenaRuntime.benchmark(self, compiled, inputs, *, warmup=3, iters=20)`

- Run `warmup` untimed calls to `self.run(compiled, inputs)`, keeping the last returned output list `out`.
- Upload all non-weight inputs once to `compiled.arena_buf`.
- Let `n_iters = max(1, iters)`. Start `time.perf_counter()`, encode `n_iters` back-to-back executions of all kernels inside one compute pass, submit once, and force GPU completion by calling `read_buffer` on `compiled.arena_buf` at the first output's root offset (`size=16`, or `min(16, compiled.arena_buf.size)`).
- Compute `elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters` and return `(out, elapsed_ms)`.

## Example

Consider a 3-layer residual MLP (`fc1: 16 -> 32`, `fc2: 32 -> 32`, `fc3: 32 -> 16`, with `F.silu` after `fc1` and `fc2` and a residual add on `fc3`), seeded with `torch.manual_seed(5)` and input `x` of shape `(2, 12, 16)`:

- `build_fused_plan` produces `3` fused `matmul` kernels.
- `compile_plan` packs the 6 weights into `weight_bytes = 8,960` bytes (`weight_offsets = {'fc1.weight': 0, 'fc1.bias': 2048, 'fc2.weight': 2304, 'fc2.bias': 6400, 'fc3.weight': 6656, 'fc3.bias': 8704}`), plans `arena_bytes = 7,680` vs `naive_bytes = 9,216` (1 arena allocation), packs uniforms with `uniform_stride = 256` (`768` total uniform bytes), and compiles only `2` pipelines (`fc1` and `fc2` share identical WGSL).
- `run` executes all `3` dispatches in `1` compute pass and matches PyTorch `float32` to `1.19e-7` (`out[0, 0, :4] = [0.658779, -1.018723, -0.656344, 1.831252]`).
- Calling `compile_plan` again with `weights_buf=compiled.weights_buf` and `arena_buf=compiled.arena_buf` leaves `pipelines_compiled == 2` and `arena_allocations == 1`.

## Constraints

- CPU cases verify `get_pipeline` caching, `compile_plan` error paths, 256-byte uniform stride alignment, arena reuse, single-pass `run`, and `benchmark` dispatch counts using a mock WebGPU device (`requires="cpu"`). Live GPU execution runs under `requires="webgpu"`.
- Float32 GPU outputs must match PyTorch / `eval_graph` within `rtol=1e-4, atol=1e-4`; `bool` outputs must match exactly with dtype `bool`.
- Cost checks require `1` arena allocation per plan (and `0` new allocations when a large-enough `arena_buf` is reused), `0` new pipeline compilations on repeated WGSL, and `1` compute pass per `run`.

## Why this matters

Static arenas and pipeline caches are the backbone of low-latency GPU runtimes such as TorchInductor's `CUDAGraphTreeManager` (`torch/_inductor/cudagraph_trees.py`), TensorRT execution contexts, and WebGPU inference engines. Pre-allocating one workspace and pre-binding uniform offsets turns graph execution into a tight loop of command-buffer dispatches with no dynamic allocator calls or shader stalls on the hot path.
