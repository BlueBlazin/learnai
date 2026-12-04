After this lesson, `forge` lowers any fused elementwise or contiguous-copy `FusedKernel` into a single executable WebGPU (`WGSL`) compute shader over the single-arena layout, packs its 16-byte-aligned uniform parameter buffer, and dispatches it on the GPU via `wgpu`.

## What is already in your file

Your file includes `Node`, `FusedKernel`, `GraphError`, `UNARY_OPS`, `BINARY_OPS`, `ViewDescriptor`, `fuse_elementwise`, `eval_plan`, `lower_broadcast_view`, and twelve given helpers for WebGPU codegen:

- `_WGSL_WORKGROUP_SIZE = 256` and `_WGSL_MATH_HELPERS`: WGSL helper functions `forge_silu(x)`, `forge_relu(x)`, `forge_rsqrt(x)`, `forge_tanh(x)` (clamped to `[-20.0, 20.0]` to avoid Metal overflow), and `forge_pow(a, b)` (exact multiply fast paths for `b == 2.0` and `b == 3.0` so negative bases do not produce NaN).
- `get_wgpu_device()` and `_create_forge_layouts(device) -> (bind_group_layout, pipeline_layout)`: shared 3-binding compute layout (`binding(0)` read-write storage, `binding(1)` read-only storage, `binding(2)` uniform).
- `_wgsl_f32_literal(val)` and `_pad_uniform_u32s(values) -> bytes`: formats WGSL `f32` constants and packs little-endian `u32` words padded to a multiple of 4 words (16 bytes).
- `_view_axis_plan(view, target_shape) -> (mode, axes)`, `_dynamic_view_wgsl(buf, prefix, mode, n_axes, linear_var, fields) -> str`, `_pack_dynamic_view_u32s(base_elem_off, view, target_shape) -> list[int]`, `_params_struct_wgsl(fields) -> str`, and `_ordered_external_operands(kernel) -> list[str]`.

Search the file for `# ---- Lesson 170: forge-wgsl-elementwise` to find the given helpers and your four stubs (`_wgsl_op_expr`, `emit_elementwise_wgsl`, `pack_elementwise_params`, and `run_wgsl_kernel`).

## Mental model

All `forge` GPU kernels share one fixed 3-binding contract verified on `wgpu` 0.33.0:

1. **`binding(0)` (`var<storage, read_write> arena: array<f32>`):** one flat activation workspace holding all runtime inputs, intermediates, and outputs at 256-byte-aligned offsets. Binding two disjoint slices of one `GPUBuffer` as mixed `read` and `read_write` fails WebGPU validation (`STORAGE_READ_WRITE` is exclusive within a dispatch), so every activation read and write goes through this single `read_write` buffer.
2. **`binding(1)` (`var<storage, read> weights: array<f32>`):** immutable weights packed into a separate read-only buffer.
3. **`binding(2)` (`var<uniform> params: Params`):** flat `u32` scalar fields padded to a multiple of 4 words (16 bytes). WGSL's `uniform` address space rejects `array<u32, N>` because its 4-byte stride is not a multiple of 16 bytes.

Because `arena` and `weights` are `array<f32>`, every byte offset from `ArenaPlan` is divided by `4` (`byte_off // 4`) before packing into `params`. Passing offsets and strided-view parameters through `params` instead of baking concrete integers into the WGSL text lets the same compiled shader run across different shapes and arena slots.

Two WGSL traps deserve care:

- **`select` argument order is reversed from `where`.** Python/NumPy `where(cond, true_val, false_val)` lowers to WGSL `select(false_val, true_val, cond)`.
- **WGSL `pow(a, b)` is undefined for `a < 0`.** Squaring negative activations must call `forge_pow(a, b)` from `_WGSL_MATH_HELPERS`, not raw `pow`.

> [!CHECK A fused elementwise kernel writes `y` at byte offset `256` in `arena` for shape `(3, 4)` (`numel = 12`). What `u32` element offset is packed into `params`, and why must `main` start with `if (idx >= params.numel) { return; }`?]
> Because `arena` is `array<f32>` (4 bytes per element), byte offset `256` becomes element offset `256 // 4 = 64`. The workgroup size is `256`, so dispatching 1 workgroup launches 256 threads; threads `12..255` would overwrite adjacent tensors in `arena` without the `idx >= params.numel` guard.

## Specification

```python
def _wgsl_op_expr(node: Node, expr_map: dict[str, str]) -> str: ...

def emit_elementwise_wgsl(
    kernel: FusedKernel,
    offsets: dict[str, int] | None = None,
) -> str: ...

def pack_elementwise_params(
    kernel: FusedKernel,
    arena_offsets: dict[str, int],
    weight_offsets: dict[str, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]: ...

def run_wgsl_kernel(
    wgsl: str,
    arena_data: np.ndarray,
    weights_data: np.ndarray,
    params_bytes: bytes,
    workgroups: tuple[int, int, int],
) -> np.ndarray: ...
```

### `_wgsl_op_expr(node, expr_map)`

Keep this exact function name and signature: later lessons (`forge-wgsl-reduction` and `forge-wgsl-matmul`) call `_wgsl_op_expr` directly.

- Maps an elementwise or `"contiguous"` SSA `node` to a WGSL expression string using `expr_map[inp]` for each operand:
  - `"contiguous"`: `expr_map[node.inputs[0]]`
  - Unary: `"neg"` -> `(-(x))`, `"exp"` -> `exp(x)`, `"log"` -> `log(x)`, `"sqrt"` -> `sqrt(x)`, `"rsqrt"` -> `forge_rsqrt(x)`, `"silu"` -> `forge_silu(x)`, `"relu"` -> `forge_relu(x)`, `"tanh"` -> `forge_tanh(x)`.
  - Binary: `"add"` -> `(a + b)`, `"sub"` -> `(a - b)`, `"mul"` -> `(a * b)`, `"div"` -> `(a / b)`, `"pow"` -> `forge_pow(a, b)`, `"gt"` -> `(a > b)`, `"lt"` -> `(a < b)`, `"eq"` -> `(a == b)`.
  - Ternary `"where"`: `select(b, a, c)` where `c, a, b` are `expr_map[node.inputs[0..2]]`.
- Raises `GraphError` for any unsupported op.

### `emit_elementwise_wgsl(kernel, offsets=None)`

- If `offsets is not None`, raises `GraphError` if any output in `kernel.outputs` is missing from `offsets`.
- Builds a `Params` struct (`_params_struct_wgsl`) with fields starting at `"numel"`, followed by dynamic view fields for each operand in `_ordered_external_operands(kernel)` (using `_view_axis_plan` and `_dynamic_view_wgsl`, choosing `"weights"` when `kernel.input_roots[op] in kernel.weight_inputs` and `"arena"` otherwise), followed by `out{oi}_off` for each output in `kernel.outputs`.
- Emits bindings 0 (`arena` `read_write`), 1 (`weights` `read`), and 2 (`params` `uniform`), includes `_WGSL_MATH_HELPERS`, and defines `@compute @workgroup_size(256)` `fn main(@builtin(global_invocation_id) gid: vec3<u32>)`.
- Guards out-of-range threads with `if (idx >= params.numel) { return; }`.
- Converts `bool` inputs from `f32` via `({read_expr} != 0.0)`, maps `"const"` nodes via `_wgsl_f32_literal` (or `"true"` / `"false"` for `bool`), emits every node in `kernel.nodes` via `_wgsl_op_expr`, and stores every output `out_name` to `arena[params.out{oi}_off + idx]` (converting `bool` via `select(0.0, 1.0, val)`).

### `pack_elementwise_params(kernel, arena_offsets, weight_offsets=None)`

- Computes `numel = math.prod(kernel.output_shape) if kernel.output_shape else 1`.
- Packs `[numel]`, followed by `_pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op], kernel.output_shape)` for each `op` in `_ordered_external_operands(kernel)` (reading `byte_off` from `weight_offsets` if `root in kernel.weight_inputs`, else `arena_offsets`), followed by `arena_offsets[out] // 4` for each `out` in `kernel.outputs`.
- Pads the word list to a multiple of 16 bytes with `_pad_uniform_u32s`.
- Returns `(params_bytes, (gx, 1, 1))` where `gx = max(1, (numel + _WGSL_WORKGROUP_SIZE - 1) // _WGSL_WORKGROUP_SIZE)`.

### `run_wgsl_kernel(wgsl, arena_data, weights_data, params_bytes, workgroups)`

- Uses `get_wgpu_device()` and `_create_forge_layouts(device)`.
- Uploads contiguous `float32` `arena_data` (at least 16 bytes), `weights_data` (substituting 4 zeros if empty, at least 16 bytes), and `params_bytes` (at least 16 bytes) into WebGPU buffers.
- Compiles `wgsl` (`entry_point="main"`), binds bindings 0, 1, 2, dispatches `workgroups` in a single compute pass, submits, and returns a 1-D `np.float32` copy read back from `arena_buf` matching `arena_data.size`.

## Example

Consider a fused multi-output elementwise kernel over `x` of shape `(3, 4)` (`numel = 12`, in `arena` at byte offset `0`) and weight bias `b` of shape `(4,)` (in `weights` at byte offset `0`), computing `s = x^2 + b`, `y = silu(s)` (at byte offset `256`), and `z = tanh(s)` (at byte offset `512`):

- `fuse_elementwise` merges all four ops into `1` `FusedKernel`.
- `pack_elementwise_params` packs 8 `u32` words (`32` bytes, 16-byte aligned):
  `(12, 0, 0, 1, 4, 1, 64, 128)` (`numel=12`, `x` contiguous offset `0`, `b` strided `(off=0, div=1, mod=4, stride=1)`, `y` offset `64`, `z` offset `128`) and workgroups `(1, 1, 1)`.
- On `x[0] = [-2.0, -1.0, 0.5, 2.0]` and `b = [0.1, -0.2, 0.3, -0.4]`, one GPU dispatch produces:
  - `y[0] = [4.033160, 0.551980, 0.348775, 3.504251]`
  - `z[0] = [0.999451, 0.664037, 0.500520, 0.998508]`

## Constraints

- WGSL structure, `_wgsl_op_expr`, and uniform packing are tested on CPU (`requires="cpu"`). Live GPU execution runs under `requires="webgpu"`.
- Float32 GPU results must match `eval_plan` within `rtol=1e-4, atol=1e-5`.
- Cost checks require `1` GPU dispatch per fused elementwise kernel regardless of DAG depth, and `workgroups == (ceil(numel / 256), 1, 1)`.

## Why this matters

Elementwise ops have arithmetic intensity below 1 FLOP/byte and are completely memory-bandwidth bound on GPUs. Compiling an entire multi-output elementwise DAG into one WGSL shader over a single static `read_write` arena eliminates intermediate global reads and writes while staying inside WebGPU's portable 8-storage-buffer limit and single-buffer usage rules.
