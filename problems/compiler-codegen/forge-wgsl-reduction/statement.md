After this lesson, `forge` lowers any fused reduction `FusedKernel` (with optional elementwise prologue, scalar epilogue, and full-row broadcast epilogue) into a shared-memory sequential-addressing tree-reduction WGSL compute shader and packs its 16-byte-aligned uniform parameters, running RMSNorm in 1 GPU dispatch and Softmax in 2 GPU dispatches.

## What is already in your file

Your file includes `REDUCE_OPS`, `GraphError`, `FusedKernel`, `_reduction_axis_info(in_shape, dim) -> (outer_size, reduce_size, inner_size) | None`, `_WGSL_MATH_HELPERS`, `_wgsl_f32_literal`, `_pad_uniform_u32s`, `_view_axis_plan`, `_dynamic_view_wgsl`, `_pack_dynamic_view_u32s`, `_params_struct_wgsl`, `_ordered_external_operands`, `_wgsl_op_expr`, `run_wgsl_kernel`, `fuse_reductions`, `compute_liveness`, `plan_arena`, and one given constant for this lesson:

- `_WGSL_REDUCE_WG = 64`: fixed workgroup thread count for reduction shaders.

Search the file for `# ---- Lesson 180: forge-wgsl-reduction` to find `_WGSL_REDUCE_WG` and your three stubs (`_partition_reduction_kernel`, `emit_reduction_wgsl`, and `pack_reduction_params`).

## Mental model

A single-axis reduction over shape `(outer_size, reduce_size, inner_size)` collapses `reduce_size` elements for each of the `outer_size * inner_size` output slices. In `forge`, one 64-thread workgroup (`wid.x = row`) owns one slice:

- `outer_i = row / params.inner_size` and `inner_i = row % params.inner_size`.
- Element `j` along the reduced axis sits at `full_idx = outer_i * params.reduce_size * params.inner_size + j * params.inner_size + inner_i`.

Each fused reduction kernel executes in four stages inside one shader:

1. **Strided prologue + per-thread accumulation.** Thread `lid` initializes `local_acc` to the identity element (`0.0` for `sum`, `-3.4028234e38` for `amax`) and loops `for (var j = lid; j < params.reduce_size; j = j + 64u)`. On each iteration it loads full-shape operands, evaluates `prologue` nodes, stores any prologue node listed in `kernel.outputs` to `arena`, and folds the reduction input into `local_acc`.
2. **Sequential-addressing shared-memory tree reduction.** Every thread writes `sdata[lid] = local_acc`, executes `workgroupBarrier()`, and halves `stride` from `32u` down to `1u`: threads with `lid < stride` combine `sdata[lid]` with `sdata[lid + stride]`, followed by `workgroupBarrier()` in **uniform control flow** (outside `if (lid < stride)`). Afterward, every thread reads `let reduced_val: f32 = sdata[0u]`.
3. **Scalar epilogue.** Every thread computes `scalar_epi` nodes (same shape as the reduced output, such as `mean`, `add(eps)`, `rsqrt` in RMSNorm), reading any scalar-shaped external operands at index `row`. Only thread `lid == 0u` writes reduced-shape outputs to `arena[params.out_off + row]`.
4. **Full-row broadcast epilogue.** If `full_epi` is non-empty (such as `x * rsqrt * weight` in RMSNorm or `exp(x - m) / sum` in Softmax), all 64 threads run a second strided loop over `j`, re-reading needed full-shape external operands and recomputing any transitively needed `prologue` nodes (such as `exp(x - m)`) before evaluating `full_epi` and writing full-shape outputs to `arena[params.out_off + full_idx]`.

> [!CHECK Why must `amax` initialize `local_acc` to `-3.4028234e38` instead of `0.0`, and why must `workgroupBarrier()` sit outside `if (lid < stride)`?]
> Initializing `amax` to `0.0` returns `0.0` instead of the true maximum whenever every element in a row is negative (and when `reduce_size < 64`, idle threads would inject `0.0` into `sdata`). Placing `workgroupBarrier()` inside `if (lid < stride)` causes non-uniform control flow, which WGSL static uniformity analysis rejects at shader compile time.

## Specification

```python
def _partition_reduction_kernel(
    kernel: FusedKernel,
) -> tuple[list[str], str, list[str], list[str]]: ...

def emit_reduction_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str: ...

def pack_reduction_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]: ...
```

### `_partition_reduction_kernel(kernel)`

- Finds all nodes in `kernel.nodes` whose `op in REDUCE_OPS`. Raises `GraphError` if there is not exactly `1` reduction node.
- Splits `kernel.nodes` at `red_idx = kernel.nodes.index(red_name)`:
  - `prologue`: `list(kernel.nodes[:red_idx])`.
  - `scalar_epi`: post-reduction nodes (`kernel.nodes[red_idx + 1:]`) whose `node.type.shape == red_node.type.shape`.
  - `full_epi`: all remaining post-reduction nodes.
- Returns `(prologue, red_name, scalar_epi, full_epi)`.

### `emit_reduction_wgsl(kernel, offsets=None)`

- If `offsets is not None`, raises `GraphError` if any output in `kernel.outputs` is missing from `offsets`.
- Calls `_partition_reduction_kernel(kernel)`. Let `full_shape = kernel.node_map[red_node.inputs[0]].type.shape` and `red_out_shape = red_node.type.shape`.
- Builds `Params` fields starting with `["outer_size", "reduce_size", "inner_size"]`.
- For each external non-const operand in `_ordered_external_operands(kernel)` order (selecting `"weights"` when `root in kernel.weight_inputs`, else `"arena"`):
  - If used by any node in `prologue | {red_name} | full_epi`, appends dynamic view fields via `_view_axis_plan(vd, full_shape)` and `_dynamic_view_wgsl(..., "full_idx", fields)`.
  - If used by any node in `scalar_epi`, appends dynamic view fields via `_view_axis_plan(vd, red_out_shape)` and `_dynamic_view_wgsl(..., "row", fields)`.
- Appends `out{oi}_off` for each output in `kernel.outputs`, then emits the 16-byte-aligned `Params` struct (`_params_struct_wgsl`), the 3 standard bindings (`arena`, `weights`, `params`), `var<workgroup> sdata: array<f32, 64>;`, `_WGSL_MATH_HELPERS`, and `@compute @workgroup_size(64)` `fn main`.
- Implements the four stages above: strided prologue loop (`j = lid; j < params.reduce_size; j += 64u`), sequential-addressing tree reduction with uniform `workgroupBarrier()`, scalar epilogue with `lid == 0u` stores, and (when `full_epi` is non-empty) second strided loop recomputing transitively required prologue nodes and storing full-row outputs.

### `pack_reduction_params(kernel, arena_offsets, weight_offsets=None)`

- Calls `_partition_reduction_kernel(kernel)` and `_reduction_axis_info(full_shape, red_node.attrs.get("dim", None))`. Raises `GraphError` if `_reduction_axis_info` returns `None`.
- Packs `[outer_size, reduce_size, inner_size]`, followed by matching `_pack_dynamic_view_u32s(byte_off // 4, vd, full_shape)` (if used in full-shape nodes) and `_pack_dynamic_view_u32s(byte_off // 4, vd, red_out_shape)` (if used in `scalar_epi`) in `_ordered_external_operands(kernel)` order, followed by `arena_offsets[out] // 4` for each output in `kernel.outputs`.
- Pads with `_pad_uniform_u32s` to a multiple of 16 bytes.
- Returns `(params_bytes, (gx, 1, 1))` where `gx = max(1, outer_size * inner_size)`.

## Example

Consider PyTorch RMSNorm `x * rsqrt(mean(x^2, dim=-1, keepdim=True) + 1e-5) * weight` on `x` of shape `(2, 3, 128)` (`reduce_size = 128 > 64`, `outer_size = 6`, `inner_size = 1`):

- `fuse_reductions` produces `1` `FusedKernel`.
- `_partition_reduction_kernel` returns:
  - `prologue = ["pow_1"]`
  - `red_name = "mean_sum"`
  - `scalar_epi = ["mean", "add", "rsqrt"]`
  - `full_epi = ["mul", "mul_1"]`
- `pack_reduction_params` returns `48` bytes (16-byte aligned, leading header `(6, 128, 1)`) and workgroups `(6, 1, 1)` (one 64-thread workgroup per row).
- Running the emitted WGSL shader on `torch.manual_seed(0)` input `x` and `weight = linspace(0.5, 1.5, 128)` matches PyTorch to `4.8e-7` in `1` GPU dispatch (`out[0, 0, :4] = [-0.541153, -0.562623, -0.124238, -0.218403]`).

## Constraints

- `_partition_reduction_kernel`, WGSL structure (`var<workgroup>`, uniform `workgroupBarrier()`, strided loops, identity initialization, prologue recomputation), and `pack_reduction_params` are tested on CPU (`requires="cpu"`). Live GPU execution runs under `requires="webgpu"`.
- Float32 GPU outputs must match PyTorch / `eval_plan` within `rtol=1e-4, atol=1e-5`.
- Cost checks require `1` GPU dispatch for RMSNorm and `2` GPU dispatches for Softmax, and `workgroups == (outer_size * inner_size, 1, 1)`.

## Why this matters

Reductions like RMSNorm and Softmax sit between every attention and MLP layer in a Transformer. Fusing the prologue, shared-memory tree reduction, and broadcast epilogue into one pass eliminates repeated global memory round-trips of the full hidden activation tensor, matching the single-pass reduction templates generated by TorchInductor (`torch/_inductor/codegen/triton.py`) and Triton's `persistent_reduction` kernels.
