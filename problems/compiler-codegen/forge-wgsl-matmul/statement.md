After this lesson, `forge` lowers any fused matmul `FusedKernel` (2-D, linear with flattened batch dims, or 3-D/4-D batched with transposed/strided inputs and an arbitrary elementwise epilogue) into a `16x16` shared-memory tiled WGSL compute shader that applies fused epilogue ops directly to each thread's register accumulator before writing to `arena`.

## What is already in your file

Your file includes `FusedKernel`, `GraphError`, `build_fused_plan`, `compute_liveness`, `plan_arena`, `eval_graph`, `_WGSL_MATH_HELPERS`, `_wgsl_f32_literal`, `_pad_uniform_u32s`, `_view_axis_plan`, `_dynamic_view_wgsl`, `_pack_dynamic_view_u32s`, `_params_struct_wgsl`, `_wgsl_op_expr`, `run_wgsl_kernel`, and two given definitions for this lesson:

- `_WGSL_TILE = 16`: shared-memory tile edge length (`16x16 = 256` threads per workgroup, `2 * 256 * 4 = 2048` bytes of workgroup storage).
- `_matmul_geometry(kernel, arena_offsets, weight_offsets) -> (M, N, K, batch_count, h_count, a_spec, b_spec)`: resolves 2-D, flattened-leading-dim linear layers, and 3-D/4-D batched matmuls (folding leading batch dimensions into `(b_idx, h_idx)` where `batch_count = B_outer * h_count`). Each spec is `(off, s0, s1, row_stride, col_stride)` in `f32` elements. Note that `_matmul_geometry` calls `_extract_matmul_and_epilogue(kernel)`.

Search the file for `# ---- Lesson 190: forge-wgsl-matmul` to find `_WGSL_TILE`, `_matmul_geometry`, and your three stubs (`_extract_matmul_and_epilogue`, `emit_matmul_wgsl`, and `pack_matmul_params`).

## Mental model

Each `(16, 16, 1)` workgroup computes one `16x16` output tile of slice `wid.z` in `[0, batch_count)`:

- Thread `(lid.x, lid.y)` maps to output element `(row, col) = (wid.y * 16 + lid.y, wid.x * 16 + lid.x)`. Notice `wid.x` indexes columns (`N`) and `wid.y` indexes rows (`M`) so adjacent threads along `lid.x` access consecutive output columns for coalesced global writes.
- Batch slice `wid.z` decomposes into `b_idx = wid.z / params.h_count` and `h_idx = wid.z % params.h_count`, giving per-slice base offsets `a_base = params.a_off + b_idx * params.a_s0 + h_idx * params.a_s1` and `b_base = params.b_off + b_idx * params.b_s0 + h_idx * params.b_s1`.
- Over `num_tiles = (params.K + 15u) / 16u` steps along `K`:
  1. Load `tile_a[lid.y * 16 + lid.x]` from `a_buf[a_base + row * params.a_rs + ak * params.a_cs]` if `row < params.M && ak < params.K`, else write `0.0`.
  2. Load `tile_b[lid.y * 16 + lid.x]` from `b_buf[b_base + bk * params.b_rs + col * params.b_cs]` if `bk < params.K && col < params.N`, else write `0.0`.
  3. Call `workgroupBarrier()` in **uniform control flow** (every thread in the workgroup participates, even when `row >= M` or `col >= N`).
  4. Accumulate `acc = fma(tile_a[lid.y * 16 + kk], tile_b[kk * 16 + lid.x], acc)` for `kk = 0..15`.
  5. Call a second `workgroupBarrier()` before the next tile iteration overwrites `tile_a` and `tile_b`.
- After the tile loop, guard with `if (row < params.M && col < params.N)`: compute `idx = wid.z * params.M * params.N + row * params.N + col`, evaluate the entire fused epilogue DAG starting from `acc` (reading external epilogue operands like bias, causal mask, or residual via dynamic views indexed by `idx`), and store every kernel output to `arena[params.out{oi}_off + idx]`.

Reading `A` and `B` through `(a_rs, a_cs)` and `(b_rs, b_cs)` handles zero-copy transposed weights (`permute(1, 0)`) and 4-D attention tensors (`permute(0, 2, 1, 3)` and `permute(0, 2, 3, 1)`) without emitting separate transpose copy kernels.

> [!CHECK Why does the K-tile loop need TWO `workgroupBarrier()` calls instead of one, and why must out-of-bounds threads still enter the `ti` loop and write `0.0` into `tile_a` and `tile_b`?]
> The first barrier ensures every thread has finished loading `tile_a` and `tile_b` before any thread reads them in the `kk` dot loop. The second barrier ensures every thread has finished reading `tile_a` and `tile_b` before fast threads start overwriting them on the next `ti` iteration. Out-of-bounds threads must enter the loop so all threads execute both barriers uniformly, and must write `0.0` so stale values from the previous tile do not corrupt partial `K` sums.

## Specification

```python
def _extract_matmul_and_epilogue(kernel: FusedKernel) -> tuple[str, list[str]]: ...

def emit_matmul_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str: ...

def pack_matmul_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]: ...
```

### `_extract_matmul_and_epilogue(kernel)`

Keep this exact function name and signature: the given `_matmul_geometry` calls `_extract_matmul_and_epilogue(kernel)`.

- Raises `GraphError` if `kernel.nodes` is empty or `kernel.node_map[kernel.nodes[0]].op != "matmul"`.
- Returns `(kernel.nodes[0], list(kernel.nodes[1:]))`.

### `emit_matmul_wgsl(kernel, offsets=None)`

- If `offsets is not None`, raises `GraphError` if any output in `kernel.outputs` is missing from `offsets`.
- Calls `_extract_matmul_and_epilogue(kernel)`. Chooses `"weights"` vs `"arena"` for `A` and `B` according to `kernel.input_roots[op] in kernel.weight_inputs`.
- Builds `Params` fields starting with the 14 geometry fields `["M", "N", "K", "h_count", "a_off", "a_s0", "a_s1", "a_rs", "a_cs", "b_off", "b_s0", "b_s1", "b_rs", "b_cs"]`.
- Collects unique external non-const operands referenced by `epilogue` in deterministic order (`epilogue_ext`), reserves dynamic view fields against `kernel.output_shape` indexed by `"idx"` via `_view_axis_plan` and `_dynamic_view_wgsl`, then reserves `out{oi}_off` for each output in `kernel.outputs`.
- Emits the 16-byte-aligned `Params` struct (`_params_struct_wgsl`), the 3 standard bindings (`arena`, `weights`, `params`), `var<workgroup> tile_a: array<f32, 256>;` and `var<workgroup> tile_b: array<f32, 256>;`, `_WGSL_MATH_HELPERS`, and `@compute @workgroup_size(16, 16, 1)` `fn main`.
- Implements the strided zero-padded `16x16` tiled GEMM loop with two uniform `workgroupBarrier()` calls, followed by the `if (row < params.M && col < params.N)` block that maps `mm_name -> "acc"`, evaluates every epilogue node via `_wgsl_op_expr`, and stores each output to `arena[params.out{oi}_off + idx]` (encoding `bool` via `select(0.0, 1.0, val)`).

### `pack_matmul_params(kernel, arena_offsets, weight_offsets=None)`

- Calls `_extract_matmul_and_epilogue(kernel)` and `_matmul_geometry(kernel, arena_offsets, weight_offsets or {})`.
- Packs `[m, n, k, h_count, *a_spec, *b_spec]`, followed by `_pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op], kernel.output_shape)` for each `op` in `epilogue_ext`, followed by `arena_offsets[out] // 4` for each output in `kernel.outputs`.
- Pads to a multiple of 16 bytes via `_pad_uniform_u32s`.
- Returns `(params_bytes, (gx, gy, gz))` where `gx = max(1, (n + 15) // 16)`, `gy = max(1, (m + 15) // 16)`, and `gz = max(1, batch_count)`.

## Example

Consider a non-multiple linear layer with transposed weights and fused epilogue: `x` `(19, 25)` @ `w^T` (`w` `(21, 25)` permuted `(1, 0)`) + `b` `(21,)` -> `silu` -> `+ res` `(19, 21)`:

- `build_fused_plan` produces `1` `FusedKernel` (`mm_name = "mm"`, `epilogue = ["ab", "act", "out"]`).
- `pack_matmul_params` packs `80` bytes (16-byte aligned) starting with the 14 geometry words `(19, 21, 25, 1, 0, 0, 0, 25, 1, 0, 0, 0, 1, 25)` (note `b_rs = 1, b_cs = 25` for transposed `w`) and grid `(2, 2, 1)`.
- On `np.random.default_rng(11)` float32 inputs, `1` GPU dispatch matches `eval_graph` to `9.5e-7` (`out[0, :4] = [-0.385200, 2.348145, -1.045784, -1.388252]`).

## Constraints

- `_extract_matmul_and_epilogue`, WGSL structure (`tile_a`/`tile_b`, strided loads, zero-padding, two `workgroupBarrier()` calls, fused epilogue emission), and `pack_matmul_params` (geometry, 16-byte alignment, `(gx, gy, gz)` grid) are tested on CPU (`requires="cpu"`). Live GPU execution runs under `requires="webgpu"`.
- Float32 GPU outputs must match `eval_graph` within `rtol=1e-4, atol=1e-4`.
- Cost checks require `1` GPU dispatch for the fused matmul + epilogue kernel and exact 3-D workgroup dimensions `(ceil(N / 16), ceil(M / 16), batch_count)`.

## Why this matters

GEMMs dominate Transformer FLOPs, and fusing bias, scaling, activations (`silu`/`relu`/`tanh`), masks, and residual adds directly onto the register accumulator avoids writing and re-reading the full `[M, N]` output matrix in global memory. CUTLASS, Triton, and TorchInductor's matmul epilogue templates (`torch/_inductor/codegen/triton.py`) use this exact register-epilogue pattern on top of shared-memory tiled GEMMs.
